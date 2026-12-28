#include "../../av1core/include/av1g/hip_check.h"
// closed-loop reconstruction kernel: the 8-bit 4:2:0 instantiation (the default) and the launcher.
// One k_recon instantiation per translation unit (k_recon_444_8.cu, k_recon_420_10.cu, k_recon_444_10.cu): in
// one module the kernels share their non-inlined helpers (rc_luma<BD>, cta_inverse_add<BD>, called from both
// layouts), which ptxas then compiles with more spills (rc_luma<8>: 15.4 KB of spill loads instead of 12.9 KB);
// that made the 4:2:0 closed loop ~2 % slower on an L4.
#include "kernels.h"
#include "dev_common.hiph"
#include "k_recon.hiph"

#include <algorithm>

GP_DEFINE_TABLE_UPLOAD(gp_upload_tables_recon)
void gp_launch_recon_444_8(const GpBatch &B, const GpParams &P, const uint32_t *dSbList, uint32_t n, hipStream_t st);
void gp_launch_recon_420_10(const GpBatch &B, const GpParams &P, const uint32_t *dSbList, uint32_t n, hipStream_t st);
void gp_launch_recon_444_10(const GpBatch &B, const GpParams &P, const uint32_t *dSbList, uint32_t n, hipStream_t st);
void gp_launch_recon_persist_444_8(const GpBatch &B, const GpParams &P, const GpReconWaveQ &Q, uint32_t maxW, hipStream_t st);
void gp_launch_recon_persist_420_10(const GpBatch &B, const GpParams &P, const GpReconWaveQ &Q, uint32_t maxW, hipStream_t st);
void gp_launch_recon_persist_444_10(const GpBatch &B, const GpParams &P, const GpReconWaveQ &Q, uint32_t maxW, hipStream_t st);

size_t gp_recon_444_8_local_bytes();
size_t gp_recon_420_10_local_bytes();
size_t gp_recon_444_10_local_bytes();

uint32_t gp_recon_persist_grid(const void *fn, uint32_t maxW, uint32_t total) {
    if (!total) return 0;
    uint32_t cap = std::min(maxW, total);
    int dev = 0, nCu = 0, bpc = 0;
    if (AV1G_HIP_CHECK(hipGetDevice(&dev)) == hipSuccess &&
        AV1G_HIP_CHECK(hipDeviceGetAttribute(&nCu, hipDeviceAttributeMultiprocessorCount, dev)) == hipSuccess &&
        AV1G_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&bpc, fn, RC_NT, 0)) == hipSuccess &&
        nCu > 0 && bpc > 0) {
        cap = std::min(cap, (uint32_t)(nCu * bpc));
    }
    return std::max<uint32_t>(1u, cap);
}

// W5/W3: bytes of k_recon global scratch per CTA (B.bigScratch = max CTAs per launch x this)
size_t gp_recon_scratch_bytes() { return RC_CTA_BIG_BYTES; }
// per-thread local memory (stack) of the deepest k_recon instantiation, the largest of any lossy-path kernel
size_t gp_recon_local_bytes() {
    hipFuncAttributes a, ap;
    const size_t own = AV1G_HIP_CHECK(hipFuncGetAttributes(&a, reinterpret_cast<const void *>(k_recon<1, 8>))) == hipSuccess ? a.localSizeBytes : 0;
    const size_t ownP = AV1G_HIP_CHECK(hipFuncGetAttributes(&ap, reinterpret_cast<const void *>(k_recon_persist<1, 8>))) == hipSuccess ? ap.localSizeBytes : 0;
    return std::max({own, ownP, gp_recon_444_8_local_bytes(), gp_recon_420_10_local_bytes(), gp_recon_444_10_local_bytes()});
}

// one wavefront step: dSbList[0, n420) with the 4:2:0 instantiation, then dSbList[n420, n420 + n444) with the 4:4:4 one
// (the same stream: the second launch reuses the per-CTA scratch slots after the first)
void gp_launch_recon(const GpBatch &B, const GpParams &P, const uint32_t *dSbList, uint32_t n420, uint32_t n444, hipStream_t st,
                     int bd) {
    if (bd == 10) {   // 10-bit batches
        if (n420) gp_launch_recon_420_10(B, P, dSbList, n420, st);
        if (n444) gp_launch_recon_444_10(B, P, dSbList + n420, n444, st);
        return;
    }
    if (n420) k_recon<1, 8><<<n420, RC_NT, 0, st>>>(B, P, dSbList), AV1G_HIP_LAUNCHED("k_recon", st);
    if (n444) gp_launch_recon_444_8(B, P, dSbList + n420, n444, st);
}

void gp_launch_recon_persist(const GpBatch &B, const GpParams &P, const GpReconWaveQ &q420, uint32_t maxW420,
                             const GpReconWaveQ &q444, uint32_t maxW444, hipStream_t st, int bd) {
    if (bd == 10) {
        if (q420.total) gp_launch_recon_persist_420_10(B, P, q420, maxW420, st);
        if (q444.total) gp_launch_recon_persist_444_10(B, P, q444, maxW444, st);
        return;
    }
    if (q420.total) {
        const uint32_t grid = gp_recon_persist_grid(reinterpret_cast<const void *>(k_recon_persist<1, 8>), maxW420, q420.total);
        k_recon_persist<1, 8><<<grid, RC_NT, 0, st>>>(B, P, q420), AV1G_HIP_LAUNCHED("k_recon_persist", st);
    }
    if (q444.total) gp_launch_recon_persist_444_8(B, P, q444, maxW444, st);
}
