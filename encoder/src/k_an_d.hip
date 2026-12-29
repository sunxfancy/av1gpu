#include "../../av1core/include/av1g/hip_check.h"
// open-loop analysis kernels (32x64, 64x32, 64x64, 16x64, 64x16).
#include "kernels.h"
#include "dev_common.hiph"
#include "k_analysis.hiph"

GP_DEFINE_TABLE_UPLOAD(gp_upload_tables_an_d)

// the staged analysis' MODE 1 kernels (k_an_x.cu), for a shape whose GpAnX is on
void gp_launch_an_x(const GpBatch &B, const GpParams &P, int bs, uint32_t n, const GpLive &L, hipStream_t st, int bd, const GpAnX &x);

// x (may be null): the shape's options of the staged analysis; its MODE 1 kernel (k_an_x.cu) when it sets any
template <int W, int H, int BS, int NW>
static void launch_an(const GpBatch &B, const GpParams &P, uint32_t n, hipStream_t st, int bd, const GpAnX *x) {
    if (!n) return;
    if constexpr (an_staged_shape(W, H))   // (16x64, 64x16 only)
        if (an_x_on(x)) { gp_launch_an_x(B, P, BS, n, GpLive{}, st, bd, *x); return; }
    uint32_t grid = (n + NW - 1) / NW;
    // non-persistent grid: short CTAs let the hardware scheduler interleave other streams (recon wavefronts)
    if (grid > (1u << 30)) grid = 1u << 30;
    if (bd == 10) k_analysis<W, H, BS, NW, 10><<<grid, NW * 32, 0, st>>>(B, P, n, GpLive{}, GpAnX{}), AV1G_HIP_LAUNCHED("k_analysis", st);
    else k_analysis<W, H, BS, NW, 8><<<grid, NW * 32, 0, st>>>(B, P, n, GpLive{}, GpAnX{}), AV1G_HIP_LAUNCHED("k_analysis", st);
}

// xs (null: none): per shape, the options of the staged analysis; mask: the shapes to launch (AV1G_BLOCK_* bits)
void gp_launch_an_d(const GpBatch &B, const GpParams &P, const uint32_t *shTotal, hipStream_t st, int bd, const GpAnX *xs,
                    uint32_t mask) {
    auto n = [&](int s) -> uint32_t { return (mask >> s) & 1 ? shTotal[s] : 0; };
    auto x = [&](int s) -> const GpAnX * { return xs ? xs + s : nullptr; };
    // 64x64 / 64x32: on wave32 (RDNA / NVIDIA), one 32-lane warp per CTA maximizes CTA/SM occupancy under
    // shared-memory limits.  On wave64 (CDNA), launching 32 threads wastes half of every 64-lane wavefront, so
    // pack NW = 2 (64 threads = 1 full wave64; 26.6 KB / 20.0 KB LDS < 64 KB CU LDS).
    int dev = 0, ws = 32;
    if (AV1G_HIP_CHECK(hipGetDevice(&dev)) == hipSuccess)
        (void)AV1G_HIP_CHECK(hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev));
    launch_an<32, 64, AV1G_BLOCK_32X64, 2>(B, P, n(AV1G_BLOCK_32X64), st, bd, x(AV1G_BLOCK_32X64));
    if (ws == 64) {
        launch_an<64, 32, AV1G_BLOCK_64X32, 2>(B, P, n(AV1G_BLOCK_64X32), st, bd, x(AV1G_BLOCK_64X32));
        launch_an<64, 64, AV1G_BLOCK_64X64, 2>(B, P, n(AV1G_BLOCK_64X64), st, bd, x(AV1G_BLOCK_64X64));
    } else {
        launch_an<64, 32, AV1G_BLOCK_64X32, 1>(B, P, n(AV1G_BLOCK_64X32), st, bd, x(AV1G_BLOCK_64X32));
        launch_an<64, 64, AV1G_BLOCK_64X64, 1>(B, P, n(AV1G_BLOCK_64X64), st, bd, x(AV1G_BLOCK_64X64));
    }
    launch_an<16, 64, AV1G_BLOCK_16X64, 2>(B, P, n(AV1G_BLOCK_16X64), st, bd, x(AV1G_BLOCK_16X64));
    launch_an<64, 16, AV1G_BLOCK_64X16, 2>(B, P, n(AV1G_BLOCK_64X16), st, bd, x(AV1G_BLOCK_64X16));
}
