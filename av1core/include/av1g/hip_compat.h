/* av1g/hip_compat.h - portable 32-lane sub-warp / wave32 & wave64 helpers for ROCm/HIP.
 *
 * Works identically on AMD RDNA (wave32, warpSize == 32), AMD CDNA (wave64, warpSize == 64),
 * and HIP-on-NVIDIA (warpSize == 32).
 *
 * AMDGPU fast paths:
 *  - av1g_shfl_xor32 / av1g_shfl_xor16 use DPP quad_perm (zero-LDS, fuses into VALU ops like
 *    v_add_f32_dpp) for XOR 1 and 2, and ds_swizzle_b32 (SWAP,4/8/16) for XOR 4, 8, and 16,
 *    replacing slow multi-instruction ds_bpermute_b32 sequences across 32-bit and 64-bit types.
 *  - av1g_shfl32(val, 0) uses single-cycle SGPR v_readlane_b32 on wave32 (RDNA) and
 *    ds_swizzle_b32 on wave64 (CDNA) instead of ds_bpermute_b32.
 */
#ifndef AV1G_HIP_COMPAT_H
#define AV1G_HIP_COMPAT_H

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>

/* Intra-wavefront barrier / scheduling fence (32-lane sub-warp sync).
 * On AMDGCN all lanes of a wavefront execute in lockstep; __builtin_amdgcn_wave_barrier()
 * is an LLVM convergence barrier (IntrNoMem), so we bracket it with compiler memory fences
 * to prevent LLVM from reordering or caching non-volatile LDS reads/writes across the sync. */
__device__ __forceinline__ void av1g_syncwarp(unsigned /*mask*/ = 0xFFFFFFFFu) {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    asm volatile("" ::: "memory");
#elif defined(__HIP_PLATFORM_NVIDIA__)
    __syncwarp();
#endif
}

/* Portable __launch_bounds__: in CUDA the 2nd arg is minBlocksPerSM, whereas in AMDGPU HIP-Clang
 * the 2nd arg is minWarpsPerEU (amdgpu-waves-per-eu). Passing CUDA's minBlocksPerSM directly
 * (e.g. 6..16) would over-constrain VGPRs and force heavy spilling on AMDGCN. */
#if defined(__HIP_PLATFORM_AMD__)
#define AV1G_LAUNCH_BOUNDS(maxThreads, ...) __launch_bounds__(maxThreads)
#else
#define AV1G_LAUNCH_BOUNDS(maxThreads, ...) __launch_bounds__(maxThreads, __VA_ARGS__)
#endif

/* 32-lane sub-warp ballot (always returns a 32-bit mask for the calling thread's 32-lane group).
 * On wave64 (CDNA), __ballot returns a 64-bit mask covering lanes 0..63; we shift by (__lane_id() & 32u)
 * so both halves [0..31] and [32..63] get their own independent 32-bit sub-warp ballot. */
__device__ __forceinline__ uint32_t av1g_ballot32(int pred) {
    const uint64_t b = __ballot(pred);
    if (warpSize == 64) {
        return (uint32_t)(b >> (__lane_id() & 32u));
    }
    return (uint32_t)b;
}

#if defined(__HIP_PLATFORM_AMD__)
/* Low-level 32-bit word XOR shuffle within a 32-lane sub-warp (valid on both wave32 and wave64):
 *  - o=1: DPP quad_perm:[1,0,3,2] (0xB1) — VALU pipe, zero LDS, fuses with add/max
 *  - o=2: DPP quad_perm:[2,3,0,1] (0x4E) — VALU pipe, zero LDS, fuses with add/max
 *  - o=4,8,16: ds_swizzle_b32 bitmask mode (SWAP,4/8/16) — single instruction, no lane-id math */
__device__ __forceinline__ int av1g_amd_xor32_i32(int x, int o) {
    if (__builtin_constant_p(o)) {
        switch (o) {
        case 1:  return __builtin_amdgcn_mov_dpp(x, 0xB1, 0xf, 0xf, true);
        case 2:  return __builtin_amdgcn_mov_dpp(x, 0x4E, 0xf, 0xf, true);
        case 4:  return __builtin_amdgcn_ds_swizzle(x, (4 << 10) | 0x1f);
        case 8:  return __builtin_amdgcn_ds_swizzle(x, (8 << 10) | 0x1f);
        case 16: return __builtin_amdgcn_ds_swizzle(x, (16 << 10) | 0x1f);
        default: break;
        }
    }
    return __shfl_xor(x, o, 32);
}

/* Low-level 32-bit word broadcast from lane 0 of each 32-lane sub-warp:
 *  - wave32 (RDNA): single-cycle v_readlane_b32 (lands directly in SGPR, zero LDS)
 *  - wave64 (CDNA): ds_swizzle_b32 offset 0 (broadcasts lane 0 to 0..31 and lane 32 to 32..63) */
__device__ __forceinline__ int av1g_amd_bcast0_i32(int x) {
    if (warpSize == 32) {
        return __builtin_amdgcn_readlane(x, 0);
    }
    return __builtin_amdgcn_ds_swizzle(x, 0);
}
#endif

/* 32-lane sub-warp shuffles (width=32 works on both wave32 and wave64). */
template <typename T>
__device__ __forceinline__ T av1g_shfl32(T val, int srcLane) {
#if defined(__HIP_PLATFORM_AMD__)
    if (__builtin_constant_p(srcLane) && srcLane == 0) {
        if constexpr (sizeof(T) == 4) {
            int w;
            memcpy(&w, &val, 4);
            w = av1g_amd_bcast0_i32(w);
            T out;
            memcpy(&out, &w, 4);
            return out;
        } else if constexpr (sizeof(T) == 8) {
            int w[2];
            memcpy(w, &val, 8);
            w[0] = av1g_amd_bcast0_i32(w[0]);
            w[1] = av1g_amd_bcast0_i32(w[1]);
            T out;
            memcpy(&out, w, 8);
            return out;
        }
    }
#endif
    return __shfl(val, srcLane, 32);
}

template <typename T>
__device__ __forceinline__ T av1g_shfl_xor32(T val, int laneMask) {
#if defined(__HIP_PLATFORM_AMD__)
    if (__builtin_constant_p(laneMask)) {
        if constexpr (sizeof(T) == 4) {
            int w;
            memcpy(&w, &val, 4);
            w = av1g_amd_xor32_i32(w, laneMask);
            T out;
            memcpy(&out, &w, 4);
            return out;
        } else if constexpr (sizeof(T) == 8) {
            int w[2];
            memcpy(w, &val, 8);
            w[0] = av1g_amd_xor32_i32(w[0], laneMask);
            w[1] = av1g_amd_xor32_i32(w[1], laneMask);
            T out;
            memcpy(&out, w, 8);
            return out;
        }
    }
#endif
    return __shfl_xor(val, laneMask, 32);
}

/* 16-lane half-warp XOR shuffle (width=16 works on both wave32 and wave64).
 * For laneMask in {1, 2, 4, 8}, XOR stays strictly inside each 16-lane group, so the
 * DPP / ds_swizzle_b32 fast path is identical to width=16. */
template <typename T>
__device__ __forceinline__ T av1g_shfl_xor16(T val, int laneMask) {
#if defined(__HIP_PLATFORM_AMD__)
    if (__builtin_constant_p(laneMask) && laneMask > 0 && laneMask < 16) {
        return av1g_shfl_xor32(val, laneMask);
    }
#endif
    return __shfl_xor(val, laneMask, 16);
}

/* 32-lane sub-warp match-any (replacement for CUDA __match_any_sync).
 * Bit-parallel, zero divergence: returns bitmask of active lanes in the 32-lane group
 * whose lower BITS bits of val equal the calling lane's val. */
template <int BITS = 32>
__device__ __forceinline__ uint32_t av1g_match_any32(uint32_t val) {
    uint32_t mask = av1g_ballot32(1);
#pragma unroll
    for (int bit = 0; bit < BITS; ++bit) {
        const int b = (int)((val >> bit) & 1u);
        const uint32_t m = av1g_ballot32(b);
        mask &= b ? m : ~m;
    }
    return mask;
}

/* 32-lane sub-warp unsigned max reduction (replacement for CUDA __reduce_max_sync). */
__device__ __forceinline__ uint32_t av1g_reduce_max32(uint32_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t ov = av1g_shfl_xor32(v, o);
        if (ov > v) v = ov;
    }
    return v;
}

/* Short sleep / backoff inside producer-consumer spin loops (replacement for CUDA __nanosleep). */
__device__ __forceinline__ void av1g_nanosleep(unsigned /*ns*/) {
#if defined(__HIP_PLATFORM_AMD__)
    __builtin_amdgcn_s_sleep(1);
#elif defined(__HIP_PLATFORM_NVIDIA__)
    __nanosleep(32);
#endif
}

#endif /* __HIPCC__ */
#endif /* AV1G_HIP_COMPAT_H */
