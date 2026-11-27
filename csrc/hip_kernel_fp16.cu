#include <__clang_cuda_math_forward_declares.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#ifndef NO_PYTORCH
// Thrust emits a gfx1100/gfx1101 clock warning for gfx1151.
// This kernel does not use the affected timing APIs.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-W#warnings"
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#pragma clang diagnostic pop
#endif

#include "feather_tiles.h"

#include <cstdint>
#include <optional>

namespace {

constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
// gfx11 uses wave32 - hardcode for consistent host/device behavior
// rocwmma::Constants::AMDGCN_WAVE_SIZE returns 64 during host compilation
constexpr int kWaveSize = 32;

// 16-row swizzle used by LDS physical mapping.
__device__ __forceinline__ constexpr int c_row_logi_to_phys_16(const int x)
{
    return ((x & 7) << 1) | ((x >> 3) & 1);
}

template <int kBlockWarpsM,
          int kBlockWarpsN,
          int kUnrollK,
          int kRepeatM,
          int kRepeatN,
          bool kEnableAWsgr,
          bool kEnableBPrefetch,
          bool kTailFree>
__global__ void mm_fp16_kernel(
    const half* __restrict__ const a,
    const half* __restrict__ const b_prepacked,
    const half* __restrict__ const bias,
    half* __restrict__ const c,
    const int64_t M,
    const int64_t N,
    const int64_t K,
    const int has_bias,
    const int group_m,
    const int group_n)
{
    constexpr int kBlockM = kWmmaM * kBlockWarpsM * kRepeatM;
    constexpr int kBlockN = kWmmaN * kBlockWarpsN * kRepeatN;

    // K0xMxK1 layout for A matrix (no extra LDS padding).
    // K1 = 8 for fp16: enables vec8 LDS reads (like CK)
    constexpr int kK1 = 8;
    // K0 = 16 / 8 = 2
    constexpr int kK0 = kWmmaK / kK1;
    constexpr int kAStrideK1 = kK1;
    constexpr int kShASize = kUnrollK * kK0 * kBlockM * kAStrideK1;

    // K0xNxK1 layout for B matrix
    constexpr int kBStrideK1 = kK1;
    constexpr int kShBSize = kUnrollK * kK0 * kBlockN * kBStrideK1;

    // C-shuffle epilogue reuses sh_a and sh_b memory. Each warp needs 16*16 halfs.
    constexpr int kCStride = kWmmaN;  // 16 elements per row

    union SharedStorage {
        struct {
            half a[kShASize];
            half b[kShBSize];
        } ab;
        half c[kBlockWarpsM * kBlockWarpsN][kWmmaM][kCStride];
    };
    __shared__ __align__(16) SharedStorage sh;

    // 2D block order: a `group_m x group_n` tile of blocks is visited before moving to the next tile,
    // so the A panel of the group_m M blocks and the B panel of the group_n N blocks both stay in L2
    // across the group. group_m == group_n == 1 is the original N-fastest (A-reuse) order.
    const int num_m_blocks = static_cast<int>((M + kBlockM - 1) / kBlockM);
    const int num_n_blocks = static_cast<int>((N + kBlockN - 1) / kBlockN);
    const int gm = group_m > 0 ? group_m : 1;
    const int gn = group_n > 0 ? group_n : 1;
    const int num_n_groups = (num_n_blocks + gn - 1) / gn;
    const int bids_per_group = gm * gn;
    const int group_id = static_cast<int>(blockIdx.x) / bids_per_group;
    const int in_group = static_cast<int>(blockIdx.x) - group_id * bids_per_group;
    const int group_m_idx = group_id / num_n_groups;
    const int group_n_idx = group_id - group_m_idx * num_n_groups;
    const int m_block_idx = group_m_idx * gm + (in_group % gm);
    const int n_block_idx = group_n_idx * gn + (in_group / gm);
    if (m_block_idx >= num_m_blocks || n_block_idx >= num_n_blocks) return;
    const int block_m = m_block_idx * kBlockM;
    const int block_n = n_block_idx * kBlockN;
    // Rows of this block that exist. The masked path clamps A to the last valid row and drops the rest in
    // the epilogue. The tail-free path is exactly the old full tile.
    const int m_rows = kTailFree ? kBlockM : static_cast<int>(min(static_cast<int64_t>(kBlockM), M - block_m));
    const int64_t m_clamp_row = M - 1;

    const int tid = static_cast<int>(threadIdx.x);
    constexpr int kThreads = kWaveSize * kBlockWarpsM * kBlockWarpsN;

    // Flattened wave mapping with 1D thread blocks.
    const int wave_id = tid / kWaveSize;
    const int warp_m = wave_id % kBlockWarpsM;
    const int warp_n = wave_id / kBlockWarpsM;
    const int lane = tid % kWaveSize;

    // Accumulator registers: 8 floats per WMMA tile in wave32 mode
    constexpr int kRepeatTiles = kRepeatM * kRepeatN;
    float acc[kRepeatTiles][8];
    #pragma unroll
    for (int r = 0; r < kRepeatTiles; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[r][i] = 0.0f;
        }
    }

    // Loading A: K0xMxK1 layout with physical/inverse row mapping and
    // wave-separated global-read ownership.
    constexpr int kAVecs = kK0 * kBlockM;
    constexpr int kAOwnerWaves = kEnableAWsgr ? kBlockWarpsM : (kBlockWarpsM * kBlockWarpsN);
    constexpr int kAOwnerThreads = kAOwnerWaves * kWaveSize;
    constexpr int kAVecsPerOwnerThread = (kAVecs + kAOwnerThreads - 1) / kAOwnerThreads;
    const auto sh_a_row_ptr = [&](const int stage, const int k0, const int m) -> half* {
        const int idx = ((stage * kK0 + k0) * kBlockM + m) * kAStrideK1;
        return &sh.ab.a[idx];
    };

    const auto load_a_lds_k0mk1 = [&](const int stage, const int64_t kk) -> void {
        // WSGR ownership: only A-owner waves issue A global->LDS stores.
        if constexpr (kEnableAWsgr) {
            if (wave_id >= kAOwnerWaves) return;
        }

        const int a_owner_tid = kEnableAWsgr ? (wave_id * kWaveSize + lane) : tid;

        // Physical LDS space is traversed directly.
        #pragma unroll
        for (int v = 0; v < kAVecsPerOwnerThread; ++v) {
            const int vec_idx = a_owner_tid + v * kAOwnerThreads;
            if (vec_idx >= kAVecs) continue;

            // Decode vec_idx to [k0][m_phys].
            const int k0 = vec_idx / kBlockM;
            const int m_phys = vec_idx % kBlockM;

            const int64_t a_row = kTailFree ? (block_m + m_phys)
                                            : ((m_phys < m_rows) ? (block_m + m_phys) : m_clamp_row);
            const int64_t a_k_raw = kk + k0 * kK1; // Start K position for this K0 slice
            const int64_t a_k = kTailFree ? a_k_raw : (a_k_raw < K ? a_k_raw : (K - kK1));
            const half* __restrict__ const a_src = a + a_row * K + a_k;

            half* __restrict__ const sh_a_dst = sh_a_row_ptr(stage, k0, m_phys);
            *reinterpret_cast<uint4*>(sh_a_dst) = *reinterpret_cast<const uint4*>(a_src);
        }
    };

    // Loading B: K0xNxK1 layout
    constexpr int kBVecs = kK0 * kBlockN;
    constexpr int kBVecsPerThread = (kBVecs + kThreads - 1) / kThreads;
    const auto sh_b_row_ptr = [&](const int stage, const int k0, const int n) -> half* {
        const int idx = ((stage * kK0 + k0) * kBlockN + n) * kBStrideK1;
        return &sh.ab.b[idx];
    };

    const auto load_b_lds_k0nk1 = [&](const int stage, const int64_t kk) -> void {
        #pragma unroll
        for (int v = 0; v < kBVecsPerThread; ++v) {
            const int vec_idx = tid + v * kThreads;
            if (vec_idx >= kBVecs) continue;

            const int k0 = vec_idx / kBlockN;
            const int n_phys = vec_idx % kBlockN;

            const int64_t b_col = kTailFree ? static_cast<int64_t>(block_n + n_phys)
                                            : min(static_cast<int64_t>(block_n + n_phys), N - 1);
            const int64_t b_k = kk + k0 * kK1;

            // The python prepack stores B in (K/8, N, 8) with logical N order.
            // Adjacent b_row values still access adjacent 8-element (uint4) chunks.
            const half* __restrict__ const b_src = b_prepacked + b_k * N + b_col * kBStrideK1;

            half* __restrict__ const sh_b_dst = sh_b_row_ptr(stage, k0, n_phys);
            *reinterpret_cast<uint4*>(sh_b_dst) = *reinterpret_cast<const uint4*>(b_src);
        }
    };

    const auto load_b_global_vec = [&](const int vec_idx, const int64_t kk) -> uint4 {
        const int k0 = vec_idx / kBlockN;
        const int n_phys = vec_idx % kBlockN;

        const int64_t b_col = kTailFree ? static_cast<int64_t>(block_n + n_phys)
                                        : min(static_cast<int64_t>(block_n + n_phys), N - 1);
        const int64_t b_k = kk + k0 * kK1;
        const half* __restrict__ const b_src = b_prepacked + b_k * N + b_col * kBStrideK1;
        return *reinterpret_cast<const uint4*>(b_src);
    };

    const auto store_b_lds_vec = [&](const int stage, const int vec_idx, const uint4 value) -> void {
        const int k0 = vec_idx / kBlockN;
        const int n_phys = vec_idx % kBlockN;

        half* __restrict__ const sh_b_dst = sh_b_row_ptr(stage, k0, n_phys);
        *reinterpret_cast<uint4*>(sh_b_dst) = value;
    };

    // Pipeline setup
    constexpr int kChunkK = kWmmaK * kUnrollK;
    const int total_chunks = static_cast<int>((K + kChunkK - 1) / kChunkK);

    // WMMA compute lambda for one sub-iteration (one stage).
    // Register-tiling: load all B fragments once, then iterate rm with A loads.
    // Reduces LDS reads from (kRepeatM*kRepeatN)*(16+16) to kRepeatN*16 + kRepeatM*16.
    const auto wmma_compute_stage = [&](const int stage) -> void {
        if (wave_id >= kBlockWarpsM * kBlockWarpsN) return;

        using fp16x16_t = uint16_t __attribute__((ext_vector_type(16)));
        using fp32x8_t = float __attribute__((ext_vector_type(8)));

        const int lane_in_subgroup = lane % 16;

        // Pre-load all B fragments (one per rn tile)
        half all_reg_b[kRepeatN][16];
        #pragma unroll
        for (int rn = 0; rn < kRepeatN; ++rn) {
            const int tile_n = warp_n + rn * kBlockWarpsN;
            const int n_col = tile_n * kWmmaN + lane_in_subgroup;

            half reg_b[16];
            #pragma unroll
            for (int k0 = 0; k0 < kK0; ++k0) {
                const half* __restrict__ const sh_b_src = sh_b_row_ptr(stage, k0, n_col);
                #pragma unroll
                for (int k1 = 0; k1 < kK1; ++k1) {
                    reg_b[k0 * kK1 + k1] = sh_b_src[k1];
                }
            }
            *reinterpret_cast<fp16x16_t*>(&all_reg_b[rn]) = *reinterpret_cast<fp16x16_t*>(&reg_b);
        }

        // For each rm: load A once, compute all rn tiles with cached B
        #pragma unroll
        for (int rm = 0; rm < kRepeatM; ++rm) {
            const int tile_m = warp_m + rm * kBlockWarpsM;
            const int m_row = tile_m * kWmmaM + lane_in_subgroup;

            half reg_a[16];
            #pragma unroll
            for (int k0 = 0; k0 < kK0; ++k0) {
                const half* __restrict__ const sh_a_src = sh_a_row_ptr(stage, k0, m_row);
                #pragma unroll
                for (int k1 = 0; k1 < kK1; ++k1) {
                    reg_a[k0 * kK1 + k1] = sh_a_src[k1];
                }
            }

            const fp16x16_t a_frag = *reinterpret_cast<const fp16x16_t*>(reg_a);

            #pragma unroll
            for (int rn = 0; rn < kRepeatN; ++rn) {
                const int repeat_idx = rm * kRepeatN + rn;
                const fp16x16_t b_frag = *reinterpret_cast<const fp16x16_t*>(all_reg_b[rn]);
                fp32x8_t c_frag = *reinterpret_cast<fp32x8_t*>(&acc[repeat_idx][0]);

                c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);

                *reinterpret_cast<fp32x8_t*>(&acc[repeat_idx][0]) = c_frag;
            }
        }
    };

    // Prologue: load first chunk into LDS
    #pragma unroll
    for (int u = 0; u < kUnrollK; ++u) {
        const int64_t k = static_cast<int64_t>(u) * kWmmaK;
        load_a_lds_k0mk1(u, k);
    }
    #pragma unroll
    for (int u = 0; u < kUnrollK; ++u) {
        const int64_t k = static_cast<int64_t>(u) * kWmmaK;
        load_b_lds_k0nk1(u, k);
    }
    __syncthreads();

    // Main loop
    for (int iter_idx = 0; iter_idx < total_chunks; ++iter_idx) {
        if constexpr (kEnableBPrefetch) {
            static_assert(kUnrollK == 2 || kUnrollK == 4);
            static_assert(kBVecsPerThread >= 1 && kBVecsPerThread <= 4);
            static_assert(kBVecs <= kBVecsPerThread * kThreads);

            struct BPrefetchStage {
                uint4 v0;
                uint4 v1;
                uint4 v2;
                uint4 v3;
            };

            const auto load_prefetch_vec = [&](uint4& dst, const int idx, const int64_t kk) -> void {
                if (idx < kBVecs) {
                    dst = load_b_global_vec(idx, kk);
                }
            };

            const auto load_prefetch_stage = [&](BPrefetchStage& dst, const int64_t kk) -> void {
                if constexpr (kBVecsPerThread >= 1) load_prefetch_vec(dst.v0, tid, kk);
                if constexpr (kBVecsPerThread >= 2) load_prefetch_vec(dst.v1, tid + kThreads, kk);
                if constexpr (kBVecsPerThread >= 3) load_prefetch_vec(dst.v2, tid + 2 * kThreads, kk);
                if constexpr (kBVecsPerThread >= 4) load_prefetch_vec(dst.v3, tid + 3 * kThreads, kk);
            };

            const auto store_prefetch_stage = [&](const int stage, const BPrefetchStage& src) -> void {
                if constexpr (kBVecsPerThread >= 1) {
                    if (tid < kBVecs) store_b_lds_vec(stage, tid, src.v0);
                }
                if constexpr (kBVecsPerThread >= 2) {
                    if (tid + kThreads < kBVecs) store_b_lds_vec(stage, tid + kThreads, src.v1);
                }
                if constexpr (kBVecsPerThread >= 3) {
                    if (tid + 2 * kThreads < kBVecs) store_b_lds_vec(stage, tid + 2 * kThreads, src.v2);
                }
                if constexpr (kBVecsPerThread >= 4) {
                    if (tid + 3 * kThreads < kBVecs) store_b_lds_vec(stage, tid + 3 * kThreads, src.v3);
                }
            };

            BPrefetchStage b_stage0_prefetch;
            BPrefetchStage b_stage1_prefetch;
            BPrefetchStage b_stage2_prefetch;
            BPrefetchStage b_stage3_prefetch;
            const bool has_next = iter_idx + 1 < total_chunks;
            const int64_t k_next = static_cast<int64_t>(iter_idx + 1) * kChunkK;

            if (has_next) {
                asm volatile("s_setprio 1" ::: "memory");
                if constexpr (kUnrollK >= 1) load_prefetch_stage(b_stage0_prefetch, k_next);
                if constexpr (kUnrollK >= 2) load_prefetch_stage(b_stage1_prefetch, k_next + kWmmaK);
                if constexpr (kUnrollK >= 3) load_prefetch_stage(b_stage2_prefetch, k_next + 2 * kWmmaK);
                if constexpr (kUnrollK >= 4) load_prefetch_stage(b_stage3_prefetch, k_next + 3 * kWmmaK);
                asm volatile("s_setprio 0" ::: "memory");
            }

            #pragma unroll
            for (int u = 0; u < kUnrollK; ++u) {
                wmma_compute_stage(u);
            }
            __syncthreads();

            if (has_next) {
                if constexpr (kUnrollK >= 1) store_prefetch_stage(0, b_stage0_prefetch);
                if constexpr (kUnrollK >= 2) store_prefetch_stage(1, b_stage1_prefetch);
                if constexpr (kUnrollK >= 3) store_prefetch_stage(2, b_stage2_prefetch);
                if constexpr (kUnrollK >= 4) store_prefetch_stage(3, b_stage3_prefetch);

                asm volatile("s_setprio 1" ::: "memory");
                #pragma unroll
                for (int u = 0; u < kUnrollK; ++u) {
                    load_a_lds_k0mk1(u, k_next + static_cast<int64_t>(u) * kWmmaK);
                }
                asm volatile("s_setprio 0" ::: "memory");
                __syncthreads();
            }
        } else {
            #pragma unroll
            for (int u = 0; u < kUnrollK; ++u) {
                wmma_compute_stage(u);
            }
            __syncthreads();

            if (iter_idx + 1 < total_chunks) {
                const int64_t k_next = static_cast<int64_t>(iter_idx + 1) * kChunkK;
                asm volatile("s_setprio 1" ::: "memory");
                #pragma unroll
                for (int u = 0; u < kUnrollK; ++u) {
                    const int64_t k = k_next + static_cast<int64_t>(u) * kWmmaK;
                    load_a_lds_k0mk1(u, k);
                }
                #pragma unroll
                for (int u = 0; u < kUnrollK; ++u) {
                    const int64_t k = k_next + static_cast<int64_t>(u) * kWmmaK;
                    load_b_lds_k0nk1(u, k);
                }
                asm volatile("s_setprio 0" ::: "memory");
                __syncthreads();
            }
        }
    }

    // Epilogue: C-Shuffle - write output with coalesced vec8 stores
    // Use LDS to transpose from column-major (WMMA layout) to row-major (coalesced)
    if (wave_id < kBlockWarpsM * kBlockWarpsN) {
        half* __restrict__ const sh_c = sh.c[wave_id][0];
        const int subgroup = lane / 16;
        const int lane_in_subgroup = lane % 16;

        #pragma unroll
        for (int rm = 0; rm < kRepeatM; ++rm) {
            #pragma unroll
            for (int rn = 0; rn < kRepeatN; ++rn) {
                const int repeat_idx = rm * kRepeatN + rn;
                const int tile_m = warp_m + rm * kBlockWarpsM;
                const int tile_n = warp_n + rn * kBlockWarpsN;
                const int64_t tile_m_base = block_m + tile_m * kWmmaM;
                const int64_t tile_n_base = block_n + tile_n * kWmmaN;
                if constexpr (!kTailFree) {
                    if (tile_m_base >= M || tile_n_base >= N) continue;
                }

                // Step 1: Write acc to LDS in column-major order (WMMA layout)
                // Each thread writes 8 values to one column
                const int col = lane_in_subgroup;
                #pragma unroll
                for (int acc_idx = 0; acc_idx < 8; ++acc_idx) {
                    // v_wmma_f32_16x16x16_f16_w32 layout:
                    // subgroup 0 (lanes 0-15) holds even rows: 0, 2, 4, 6, 8, 10, 12, 14
                    // subgroup 1 (lanes 16-31) holds odd rows: 1, 3, 5, 7, 9, 11, 13, 15
                    const int row_logi = acc_idx * 2 + subgroup;
                    const int row_phys = c_row_logi_to_phys_16(row_logi);
                    sh_c[row_phys * kCStride + col] = __float2half_rn(acc[repeat_idx][acc_idx]);
                }

                // Wave executes in lockstep (SIMT), so all writes complete before reads
                // No explicit barrier needed within a wave

                // Step 2: Read from LDS in row-major order for coalesced global write
                // 32 threads -> 16 rows, 2 threads per row, each handles 8 columns
                const int read_row = lane / 2;
                const int read_row_phys = c_row_logi_to_phys_16(read_row);
                const int col_half = lane % 2;  // 0 = cols 0-7, 1 = cols 8-15
                const int read_col_base = col_half * 8;

                const int64_t out_row = tile_m_base + read_row;
                const int64_t out_col = tile_n_base + read_col_base;
                if constexpr (!kTailFree) {
                    if (out_row >= M || out_col >= N) continue;
                }

                half* __restrict__ const out_ptr = c + out_row * N + out_col;
                half* __restrict__ const h = sh_c + read_row_phys * kCStride + read_col_base;

                if (has_bias) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        h[i] = __hadd(h[i], bias[out_col + i]);
                    }
                }

                *reinterpret_cast<uint4*>(out_ptr) = *reinterpret_cast<uint4*>(h);
            }
        }
    }
}

} // namespace

template <int M, int N, int U, int RM, int RN>
struct ConfigTag {
    static constexpr int kBlockWarpsM = M;
    static constexpr int kBlockWarpsN = N;
    static constexpr int kUnrollK = U;
    static constexpr int kRepeatM = RM;
    static constexpr int kRepeatN = RN;
};

template <typename Config>
constexpr bool should_enable_a_wsgr_by_heuristic(const int64_t M)
{
    if constexpr (Config::kBlockWarpsN == 1) {
        return false;
    }

    // Region 1: tiny-M tiles (repeat_m=1) and very tall tiles (repeat_m=8)
    // do not benefit from concentrating A stores onto owner waves.
    if constexpr (Config::kRepeatM == 1 || Config::kRepeatM >= 8) {
        return false;
    }

    // Region 2: repeat_m=2 only helps on tall wave layouts.
    // u=2 stays mildly positive across the sweep. u=4 flips on at M ~= 512.
    if constexpr (Config::kRepeatM == 2) {
        if constexpr (Config::kBlockWarpsM > Config::kBlockWarpsN) {
            return Config::kUnrollK == 2 || M >= 512;
        }
        return false;
    }

    // Region 3: repeat_m=4 is only consistently positive on balanced square tiles
    // with the lighter u=2 chunk schedule.
    return Config::kBlockWarpsM == Config::kBlockWarpsN && Config::kUnrollK == 2;
}

template <typename Config>
constexpr bool should_enable_b_prefetch_by_heuristic(
    const int64_t M,
    const int64_t N,
    const int64_t K)
{
    constexpr int kBlockN = kWmmaN * Config::kBlockWarpsN * Config::kRepeatN;

    // Region 1: long-K / refill-dominated shapes.
    // Wide-N config families are consistently positive here.
    if (K >= 8192) {
        if constexpr (Config::kBlockWarpsN >= 4) {
            return true;
        }

        // Balanced narrow-N families only help at small-M.
        if constexpr (Config::kBlockWarpsM == Config::kBlockWarpsN) {
            return M <= 512;
        }

        // Asymmetric narrow-N families help for tiny-M and large-M, but not the mid-M crossover.
        return M <= 256 || M >= 2048;
    }

    // Region 2: short-K / wide-N shapes.
    // Only the wide-N tiles benefit, and only until M grows past the crossover.
    if (K <= 2048 && N >= 8192) {
        if constexpr (kBlockN >= 256) {
            return M <= 2048;
        }
        return false;
    }

    return false;
}

template <typename Config, bool kAWsgr, bool kBPrefetch, bool kTailFree>
void launch_mm_fp16_kernel(
    const half* const a,
    const half* const b_prepacked,
    const half* const bias,
    half* const c,
    const int64_t M,
    const int64_t N,
    const int64_t K,
    const int has_bias,
    hipStream_t stream)
{
    constexpr int kBlockM = kWmmaM * Config::kBlockWarpsM * Config::kRepeatM;
    constexpr int kBlockN = kWmmaN * Config::kBlockWarpsN * Config::kRepeatN;
    constexpr int kThreadsPerBlock = kWaveSize * Config::kBlockWarpsM * Config::kBlockWarpsN;
    const int num_m_blocks = static_cast<int>((M + kBlockM - 1) / kBlockM);
    const int num_n_blocks = static_cast<int>((N + kBlockN - 1) / kBlockN);
    const int64_t weight_bytes = N * K * 2;

    // A 2D group keeps both panels resident: gm*block_m*K*2 bytes of A and gn*block_n*K*2 bytes of B.
    // The measured default is the original N-fastest order: it keeps the A panel hot and is faster on
    // almost every cell. The exception is a weight large enough that a B panel is the thing worth
    // reusing across M blocks. The weight-streaming cells are the only place the group paid.
    int group_m = 1;
    int group_n = 1;
    if (M <= 512 && num_m_blocks > 1 && weight_bytes >= (512 << 20)) {
        group_m = 8;
        group_n = 1;
    }

    const int num_m_groups = (num_m_blocks + group_m - 1) / group_m;
    const int num_n_groups = (num_n_blocks + group_n - 1) / group_n;
    const int grid_blocks = num_m_groups * num_n_groups * group_m * group_n;
    const dim3 block(kThreadsPerBlock, 1, 1);
    const dim3 grid(static_cast<uint32_t>(grid_blocks), 1, 1);
    hipLaunchKernelGGL(
        (mm_fp16_kernel<Config::kBlockWarpsM, Config::kBlockWarpsN, Config::kUnrollK, Config::kRepeatM,
                        Config::kRepeatN, kAWsgr, kBPrefetch, kTailFree>),
        grid, block, 0, stream,
        a, b_prepacked, bias, c,
        M, N, K,
        has_bias,
        group_m,
        group_n);
}

template <typename Config, bool kAWsgr, bool kBPrefetch>
void launch_mm_fp16_variant(
    const half* const a,
    const half* const b_prepacked,
    const half* const bias,
    half* const c,
    const int64_t M,
    const int64_t N,
    const int64_t K,
    const int has_bias,
    const bool tail_free,
    hipStream_t stream)
{
    if (tail_free) {
        launch_mm_fp16_kernel<Config, kAWsgr, kBPrefetch, true>(
            a, b_prepacked, bias, c, M, N, K, has_bias, stream);
    } else {
        launch_mm_fp16_kernel<Config, kAWsgr, kBPrefetch, false>(
            a, b_prepacked, bias, c, M, N, K, has_bias, stream);
    }
}

template <typename Config>
void launch_mm_fp16_configured(
    const half* const a,
    const half* const b_prepacked,
    const half* const bias,
    half* const c,
    const int64_t M,
    const int64_t N,
    const int64_t K,
    const int has_bias,
    hipStream_t stream)
{
    constexpr int kBlockM = kWmmaM * Config::kBlockWarpsM * Config::kRepeatM;
    constexpr int kBlockN = kWmmaN * Config::kBlockWarpsN * Config::kRepeatN;
    constexpr int kChunkK = kWmmaK * Config::kUnrollK;

    const bool enable_a_wsgr = should_enable_a_wsgr_by_heuristic<Config>(M);
    const bool enable_b_prefetch = should_enable_b_prefetch_by_heuristic<Config>(M, N, K);
    const bool tail_free = M % kBlockM == 0 && N % kBlockN == 0 && K % kChunkK == 0;

    if (enable_a_wsgr) {
        if (enable_b_prefetch) {
            launch_mm_fp16_variant<Config, true, true>(a, b_prepacked, bias, c, M, N, K, has_bias, tail_free, stream);
        } else {
            launch_mm_fp16_variant<Config, true, false>(a, b_prepacked, bias, c, M, N, K, has_bias, tail_free, stream);
        }
    } else {
        if (enable_b_prefetch) {
            launch_mm_fp16_variant<Config, false, true>(a, b_prepacked, bias, c, M, N, K, has_bias, tail_free, stream);
        } else {
            launch_mm_fp16_variant<Config, false, false>(a, b_prepacked, bias, c, M, N, K, has_bias, tail_free, stream);
        }
    }
}


extern "C" bool launch_mm_fp16(
    const half* const a,
    const half* const b_prepacked,
    const half* const bias,
    half* const c,
    const int64_t M,
    const int64_t N,
    const int64_t K,
    const int has_bias,
    const int block_warps_m,
    const int block_warps_n,
    const int unroll_k,
    const int repeat_m,
    const int repeat_n,
    hipStream_t stream)
{
    const auto try_launch = [&](const auto tag) -> bool {
        if (block_warps_m == decltype(tag)::kBlockWarpsM &&
            block_warps_n == decltype(tag)::kBlockWarpsN &&
            unroll_k == decltype(tag)::kUnrollK &&
            repeat_m == decltype(tag)::kRepeatM &&
            repeat_n == decltype(tag)::kRepeatN) {
            launch_mm_fp16_configured<decltype(tag)>(
                a, b_prepacked, bias, c,
                M, N, K,
                has_bias,
                stream);
            return true;
        }
        return false;
    };

#define FEATHER_TRY_MM_FP16_TILE(m, n, u, rm, rn) || try_launch(ConfigTag<m, n, u, rm, rn>{})
    return false FEATHER_MM_FP16_TILES(FEATHER_TRY_MM_FP16_TILE);
#undef FEATHER_TRY_MM_FP16_TILE
}

#ifndef NO_PYTORCH
void mm_fp16(
    const torch::stable::Tensor& a,
    const torch::stable::Tensor& b_prepacked,
    const std::optional<torch::stable::Tensor>& bias,
    torch::stable::Tensor& c,
    const int64_t block_warps_m,
    const int64_t block_warps_n,
    const int64_t unroll_k,
    const int64_t repeat_m,
    const int64_t repeat_n)
{
    STD_TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
    STD_TORCH_CHECK(b_prepacked.is_cuda(), "b_prepacked must be a CUDA tensor");
    STD_TORCH_CHECK(c.is_cuda(), "c must be a CUDA tensor");
    const auto device_index = a.get_device_index();
    STD_TORCH_CHECK(b_prepacked.get_device_index() == device_index, "b_prepacked must be on the same device as a");
    STD_TORCH_CHECK(c.get_device_index() == device_index, "c must be on the same device as a");

    STD_TORCH_CHECK(a.scalar_type() == torch::stable::ScalarType::Half, "a must be float16");
    STD_TORCH_CHECK(b_prepacked.scalar_type() == torch::stable::ScalarType::Half, "b_prepacked must be float16");
    STD_TORCH_CHECK(c.scalar_type() == torch::stable::ScalarType::Half, "c must be float16");

    STD_TORCH_CHECK(a.dim() == 2, "a must be 2D");
    STD_TORCH_CHECK(b_prepacked.dim() == 3, "b_prepacked must be 3D (K/8, N, 8)");
    STD_TORCH_CHECK(c.dim() == 2, "c must be 2D");

    const int64_t M = a.size(0);
    const int64_t K = a.size(1);
    const int64_t N = b_prepacked.size(1);
    const int64_t k_pad = ((K + 127) / 128) * 128;
    STD_TORCH_CHECK(K % kWmmaK == 0, "K must be divisible by 16");
    STD_TORCH_CHECK(N % kWmmaN == 0, "N must be divisible by 16");
    STD_TORCH_CHECK(b_prepacked.size(0) == k_pad / 8, "b_prepacked.shape[0] must equal K_pad/8 (", k_pad / 8, ")");
    STD_TORCH_CHECK(b_prepacked.size(2) == 8, "b_prepacked.shape[2] must be 8");
    STD_TORCH_CHECK(c.size(0) == M, "c.shape[0] must equal M");
    STD_TORCH_CHECK(c.size(1) == N, "c.shape[1] must equal N");

    // Contiguous fast path requirements
    STD_TORCH_CHECK(a.stride(0) == K, "a.stride(0) must equal K (", K, ")");
    STD_TORCH_CHECK(a.stride(1) == 1, "a.stride(1) must be 1");
    STD_TORCH_CHECK(b_prepacked.stride(0) == N * 8, "b_prepacked.stride(0) must equal N*8 (", N * 8, ")");
    STD_TORCH_CHECK(b_prepacked.stride(1) == 8, "b_prepacked.stride(1) must be 8");
    STD_TORCH_CHECK(b_prepacked.stride(2) == 1, "b_prepacked.stride(2) must be 1");
    STD_TORCH_CHECK(c.stride(0) == N, "c.stride(0) must equal N (", N, ")");
    STD_TORCH_CHECK(c.stride(1) == 1, "c.stride(1) must be 1");

    if (bias.has_value()) {
        STD_TORCH_CHECK(bias.has_value(), "bias must be provided when has_bias=True");
        const auto& bias_t = *bias;
        STD_TORCH_CHECK(bias_t.is_cuda(), "bias must be a CUDA tensor");
        STD_TORCH_CHECK(bias_t.get_device_index() == device_index, "bias must be on the same device as a");
        STD_TORCH_CHECK(bias_t.scalar_type() == torch::stable::ScalarType::Half, "bias must be float16");
        STD_TORCH_CHECK(bias_t.numel() == N, "bias must have N elements");
    }

    torch::stable::accelerator::DeviceGuard device_guard(device_index);

    void* raw_stream = nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(device_index, &raw_stream));
    const auto stream = reinterpret_cast<hipStream_t>(raw_stream);

    const half* const a_ptr = reinterpret_cast<const half*>(a.const_data_ptr());
    const half* const b_ptr = reinterpret_cast<const half*>(b_prepacked.const_data_ptr());
    const half* const bias_ptr = bias.has_value() ? reinterpret_cast<const half*>(bias->const_data_ptr()) : nullptr;
    half* const c_ptr = reinterpret_cast<half*>(c.mutable_data_ptr());

    const auto is_aligned_16 = [](const void* const p) {
        return (reinterpret_cast<uintptr_t>(p) & 0xFu) == 0u;
    };
    STD_TORCH_CHECK(is_aligned_16(a_ptr), "a data pointer must be 16-byte aligned");
    STD_TORCH_CHECK(is_aligned_16(b_ptr), "b_prepacked data pointer must be 16-byte aligned");
    STD_TORCH_CHECK(is_aligned_16(c_ptr), "c data pointer must be 16-byte aligned");

    const int64_t threads_per_block = kWaveSize * block_warps_m * block_warps_n;
    STD_TORCH_CHECK(threads_per_block <= 1024, "Block size exceeds HIP thread-per-block limit");

    const bool launched = launch_mm_fp16(
        a_ptr, b_ptr, bias_ptr, c_ptr,
        M, N, K,
        bias.has_value() ? 1 : 0,
        block_warps_m, block_warps_n, unroll_k, repeat_m, repeat_n,
        stream);
    STD_TORCH_CHECK(launched, "Unsupported config");

    const hipError_t launch_err = hipGetLastError();
    STD_TORCH_CHECK(launch_err == hipSuccess, "mm_fp16 kernel launch failed: ", hipGetErrorString(launch_err));
}

STABLE_TORCH_LIBRARY_FRAGMENT(feather_ops, m)
{
    m.def(
        "mm_fp16("
        "Tensor a, "
        "Tensor b_prepacked, "
        "Tensor? bias, "
        "Tensor(a!) c, "
        "int block_warps_m, "
        "int block_warps_n, "
        "int unroll_k, "
        "int repeat_m, "
        "int repeat_n"
        ") -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(feather_ops, CUDA, m)
{
    m.impl("mm_fp16", TORCH_BOX(&mm_fp16));
}
#endif
