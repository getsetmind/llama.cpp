#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

#include <type_traits>
#include <atomic>
#include <cstdlib>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

template<typename Input>
static void top_k_cub(ggml_cuda_pool & pool,
                      Input            src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    // Limit input bytes per CUB sort chunk; CUB scratch is allocated separately.
    static const size_t sort_chunk_bytes = []() -> size_t {
        const size_t default_bytes = 1 << 26;
        const char * value = std::getenv("GGML_CUDA_TOP_K_SORT_CHUNK_MIB");
        if (value == nullptr) {
            return default_bytes;
        }
        char * end = nullptr;
        const long mib = std::strtol(value, &end, 10);
        if (end == value || *end != '\0' || mib < 1 || mib > 64) {
            GGML_LOG_WARN("ggml_cuda_op_top_k: ignoring invalid GGML_CUDA_TOP_K_SORT_CHUNK_MIB, expected 1..64\n");
            return default_bytes;
        }
        GGML_LOG_INFO("ggml_cuda_op_top_k: CUB sort input chunk limit = %ld MiB\n", mib);
        return (size_t) mib << 20;
    }();
    const int64_t chunk_nrows = use_cub ?
        ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows, sort_chunk_bytes) :
        ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    static const bool batched_radix = getenv("GGML_CUDA_BATCHED_TOP_K_RADIX") != nullptr &&
                                      std::atoi(getenv("GGML_CUDA_BATCHED_TOP_K_RADIX")) != 0;
    if (batched_radix && nrows >= 32 && ncols > 16384 && ncols <= 65536 &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_TURING) {
        // 行をまとめて選択し、histogramの一時領域を4 MiB以内に抑える
        const int blocks_per_row = std::min<int64_t>((ncols + 1023) / 1024, 64);
        const int chunk_nrows = std::min<int64_t>(nrows, (1 << 22) / (blocks_per_row * 256 * sizeof(int)));
        for (int64_t row = 0; row < nrows; row += chunk_nrows) {
            const int iter_nrows = std::min<int64_t>(chunk_nrows, nrows - row);
            top_k_radix_cuda(pool, src0_d + row * ncols, dst_d + row * k, ncols, iter_nrows, k, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const bool batched_wide = getenv("GGML_CUDA_BATCHED_TOP_K_WIDE") != nullptr &&
                                     std::atoi(getenv("GGML_CUDA_BATCHED_TOP_K_WIDE")) != 0;
    if (batched_wide && nrows >= 32 && ncols > 8192 && ncols <= 16384 &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_TURING) {
        // 長文の行別起動を減らし、sort用入力の一時領域を1 MiB以内に抑える
        const int chunk_nrows = std::min<int64_t>(nrows, (1 << 20) / (ncols * sizeof(int)));
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
        int * tmp_dst = temp_dst_alloc.get();
        for (int64_t row = 0; row < nrows; row += chunk_nrows) {
            const int iter_nrows = std::min<int64_t>(chunk_nrows, nrows - row);
            argsort_f32_i32_cuda_cub(pool, src0_d + row * ncols, tmp_dst, ncols, iter_nrows,
                                    GGML_SORT_ORDER_DESC, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(dst_d + row * k, k * sizeof(int), tmp_dst, ncols * sizeof(int),
                                         k * sizeof(int), iter_nrows, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    static const bool batched = getenv("GGML_CUDA_BATCHED_TOP_K") != nullptr &&
                                std::atoi(getenv("GGML_CUDA_BATCHED_TOP_K")) != 0;
    const int min_rows = ncols <= 1024 ? 2 : ncols <= 4096 ? 16 : 32;
    if (batched && nrows >= min_rows && ncols <= 8192 &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_TURING) {
        // 一時領域を抑えながら行ごとの起動をまとめる
        const int chunk_nrows = std::min<int64_t>(nrows, (1 << 20) / (ncols * sizeof(int)));
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
        int * tmp_dst = temp_dst_alloc.get();
        for (int64_t row = 0; row < nrows; row += chunk_nrows) {
            const int iter_nrows = std::min<int64_t>(chunk_nrows, nrows - row);
            argsort_f32_i32_cuda_bitonic(src0_d + row * ncols, tmp_dst, ncols, iter_nrows,
                                        GGML_SORT_ORDER_DESC, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(dst_d + row * k, k * sizeof(int), tmp_dst, ncols * sizeof(int),
                                         k * sizeof(int), iter_nrows, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }

    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

bool ggml_cuda_match_top_k_qsa(const ggml_cgraph * graph, int index, ggml_cuda_top_k_qsa_match & match) {
#ifdef CUB_TOP_K_AVAILABLE
    static const bool enabled = getenv("GGML_CUDA_QSA_TOP_K") != nullptr && std::atoi(getenv("GGML_CUDA_QSA_TOP_K")) != 0;
    if (!enabled) {
        return false;
    }
    static const bool diagnose = getenv("GGML_CUDA_QSA_TOP_K_DIAG") != nullptr;
    static std::atomic<int> diagnostics { 0 };
    const bool log_match = diagnose && graph->nodes[index]->op == GGML_OP_GET_ROWS &&
            graph->nodes[index]->src[0]->type == GGML_TYPE_F32 && graph->nodes[index]->src[0]->ne[0] <= 128 &&
            diagnostics.fetch_add(1) < 4;
    auto reject = [&](const char * reason, int offset = -1) {
        if (log_match) {
            GGML_LOG_INFO("qsa_match_diag: reject=%s offset=%d\n", reason, offset);
        }
        return false;
    };
    if (log_match) {
        GGML_LOG_INFO("qsa_match_diag: scores=%lld,%lld,%lld cells=%lld\n",
            (long long) graph->nodes[index]->src[0]->ne[0], (long long) graph->nodes[index]->src[0]->ne[1],
            (long long) graph->nodes[index]->src[0]->ne[2], (long long) graph->nodes[index]->src[1]->ne[0]);
        for (int offset = 0; offset < 8 && index + offset < graph->n_nodes; ++offset) {
            const ggml_tensor * node = graph->nodes[index + offset];
            GGML_LOG_INFO("qsa_match_diag: offset=%d op=%s flags=%d uses=%d name=%s\n", offset,
                ggml_op_name(node->op), node->flags, ggml_node_get_use_count(graph, index + offset), node->name);
            auto log_tensor = [offset](const char * role, const ggml_tensor * tensor) {
                if (tensor == nullptr) {
                    return;
                }
                GGML_LOG_INFO("qsa_match_diag: offset=%d role=%s type=%s ne=%lld,%lld,%lld,%lld nb=%zu,%zu,%zu,%zu\n",
                    offset, role, ggml_type_name(tensor->type),
                    (long long) tensor->ne[0], (long long) tensor->ne[1],
                    (long long) tensor->ne[2], (long long) tensor->ne[3],
                    tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3]);
            };
            log_tensor("node", node);
            log_tensor("src0", node->src[0]);
            log_tensor("src1", node->src[1]);
        }
    }
    if (index + 4 >= graph->n_nodes) {
        return reject("minimum_node_count");
    }
    const std::initializer_list<ggml_op> cast_ops = {
        GGML_OP_GET_ROWS, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_CPY,
        GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_TOP_K,
    };
    const std::initializer_list<ggml_op> reshape_ops = {
        GGML_OP_GET_ROWS, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_TOP_K,
    };
    const std::initializer_list<ggml_op> ready_ops = {
        GGML_OP_GET_ROWS, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_TOP_K,
    };
    const ggml_op mask_op = graph->nodes[index + 3]->op;
    const auto ops = mask_op == GGML_OP_CPY ? cast_ops : mask_op == GGML_OP_RESHAPE ? reshape_ops : ready_ops;
    const int last = index + (int) ops.size() - 1;
    if (last >= graph->n_nodes) {
        return reject("pattern_node_count");
    }
    for (int offset = 0; offset < (int) ops.size(); ++offset) {
        const ggml_tensor * node = graph->nodes[index + offset];
        if (node->op != ops.begin()[offset] || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return reject("operation_or_compute_flag", offset);
        }
        // Treat the cast CPY self-reference separately from external references.
        if (offset < (int) ops.size() - 1 && ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ggml_node_get_use_count(graph, index + offset) != (node->op == GGML_OP_CPY ? 2 : 1))) {
            return reject("output_or_use_count", offset);
        }
    }
    if (!ggml_check_edges(graph, index, { { 1, 0, 0 }, { 2, 0, 1 } })) {
        return reject("gather_permute_cont_edges");
    }
    const ggml_tensor * gather = graph->nodes[index];
    const ggml_tensor * scores = gather->src[0];
    const ggml_tensor * cells = gather->src[1];
    const ggml_tensor * expanded = graph->nodes[index + 2];
    const ggml_tensor * add = graph->nodes[last - 1];
    ggml_tensor * dst = graph->nodes[last];
    if (add->src[0] != expanded || dst->src[0] != add) {
        return reject("add_topk_edges");
    }
    const ggml_tensor * mask = add->src[1];
    if (ops.size() != ready_ops.size()) {
        const ggml_tensor * reshaped = graph->nodes[last - 2];
        if (mask != reshaped) {
            return reject("mask_reshape_edge");
        }
        mask = reshaped->src[0];
    }
    // If the mask cast runs on the CPU, read the transferred F32 tensor directly.
    if (ops.size() == cast_ops.size()) {
        const ggml_tensor * cast = graph->nodes[index + 3];
        if (mask != cast || cast->type != GGML_TYPE_F32 || cast->src[0]->type != GGML_TYPE_F16) {
            return reject("mask_cast_edge_or_type");
        }
        mask = cast->src[0];
    } else if (mask->type != GGML_TYPE_F32) {
        return reject("mask_type");
    }
    if (scores->type != GGML_TYPE_F32 || cells->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(scores) || !ggml_is_contiguous(cells) || !ggml_is_contiguous(mask) ||
            !ggml_is_contiguous(expanded) || !ggml_is_contiguous(dst)) {
        return reject("type_or_contiguity");
    }
    const int64_t n_tokens = scores->ne[0];
    const int64_t n_blocks = scores->ne[1];
    const int64_t n_streams = scores->ne[2];
    const int64_t n_cells = cells->ne[0];
    // Fuse only the validated single-query case; multiple queries regressed in isolated tests.
    if (n_tokens != 1) {
        return reject("multiple_queries");
    }
    if (scores->ne[3] != 1 || cells->ne[1] != n_streams || ggml_nrows(cells) != n_streams ||
            n_tokens <= 0 || n_blocks <= 0 || n_cells <= 0 || n_cells > INT_MAX ||
            ggml_nelements(mask) != n_cells*n_tokens*n_streams ||
            expanded->ne[0] != n_cells || expanded->ne[1] != n_tokens || expanded->ne[2] != n_streams || expanded->ne[3] != 1 ||
            !ggml_are_same_shape(expanded, add->src[1]) || !ggml_are_same_shape(expanded, add) ||
            dst->ne[1] != n_tokens || dst->ne[2] != n_streams || dst->ne[3] != 1 || dst->ne[0] <= 0 || dst->ne[0] > n_cells) {
        return reject("shape");
    }
    // Verify that the expanded cell and token axes are swapped by comparing strides.
    const ggml_tensor * permuted = graph->nodes[index + 1];
    if (permuted->ne[0] != n_cells || permuted->ne[1] != n_tokens || permuted->ne[2] != n_streams ||
            permuted->nb[0] != gather->nb[1] || permuted->nb[1] != gather->nb[0] || permuted->nb[2] != gather->nb[2]) {
        return reject("permute_shape_or_stride");
    }
    match = { scores, cells, mask, dst, (int) ops.size() };
    if (log_match) {
        GGML_LOG_INFO("qsa_match_diag: matched nodes=%d\n", match.node_count);
    }
    return true;
#else
    GGML_UNUSED(graph);
    GGML_UNUSED(index);
    GGML_UNUSED(match);
    return false;
#endif
}

#ifdef CUB_TOP_K_AVAILABLE
template<typename Mask>
struct qsa_score_at_cell {
    const float * scores;
    const int32_t * cells;
    const Mask * mask;
    int64_t token_stride;

    __host__ __device__ float operator()(int cell) const {
        const float score = scores[(int64_t) cells[cell]*token_stride];
        if constexpr (std::is_same<Mask, half>::value) {
            return score + __half2float(mask[cell]);
        } else {
            return score + mask[cell];
        }
    }
};

template<typename Mask>
static void top_k_qsa_cuda(ggml_backend_cuda_context & ctx, const ggml_cuda_top_k_qsa_match & match) {
    const int64_t n_tokens = match.scores->ne[0];
    const int64_t n_blocks = match.scores->ne[1];
    const int64_t n_cells = match.cells->ne[0];
    const int64_t width = match.dst->ne[0];
    for (int64_t stream = 0; stream < match.scores->ne[2]; ++stream) {
        for (int64_t token = 0; token < n_tokens; ++token) {
            const int64_t row = stream*n_tokens + token;
            qsa_score_at_cell<Mask> transform {
                (const float *) match.scores->data + stream*n_blocks*n_tokens + token,
                (const int32_t *) match.cells->data + stream*n_cells,
                (const Mask *) match.mask->data + row*n_cells,
                n_tokens,
            };
            auto input = cuda::make_transform_iterator(cuda::make_counting_iterator(0), transform);
            top_k_cub(ctx.pool(), input, (int *) match.dst->data + row*width, (int) n_cells, (int) width, ctx.stream());
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

void ggml_cuda_op_top_k_qsa(ggml_backend_cuda_context & ctx, const ggml_cuda_top_k_qsa_match & match) {
#ifdef CUB_TOP_K_AVAILABLE
    if (match.mask->type == GGML_TYPE_F16) {
        top_k_qsa_cuda<half>(ctx, match);
    } else {
        top_k_qsa_cuda<float>(ctx, match);
    }
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(match);
    GGML_ABORT("QSA top-k requires CUB DeviceTopK");
#endif
}
