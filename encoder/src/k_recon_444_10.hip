#include "../../av1core/include/av1g/hip_check.h"
// closed-loop reconstruction kernel: the 10-bit 4:4:4 instantiation (one per translation unit, see k_recon.cu).
#include "kernels.h"
#include "dev_common.hiph"
#include "k_recon.hiph"

GP_DEFINE_TABLE_UPLOAD(gp_upload_tables_recon_444_10)
uint32_t gp_recon_persist_grid(const void *fn, uint32_t maxW, uint32_t total);

void gp_launch_recon_444_10(const GpBatch &B, const GpParams &P, const uint32_t *dSbList, uint32_t n, hipStream_t st) {
    k_recon<0, 10><<<n, RC_NT, 0, st>>>(B, P, dSbList), AV1G_HIP_LAUNCHED("k_recon", st);
}
void gp_launch_recon_persist_444_10(const GpBatch &B, const GpParams &P, const GpReconWaveQ &Q, uint32_t maxW, hipStream_t st) {
    const uint32_t grid = gp_recon_persist_grid(reinterpret_cast<const void *>(k_recon_persist<0, 10>), maxW, Q.total);
    k_recon_persist<0, 10><<<grid, RC_NT, 0, st>>>(B, P, Q), AV1G_HIP_LAUNCHED("k_recon_persist", st);
}
size_t gp_recon_444_10_local_bytes() {
    hipFuncAttributes a, ap;
    const size_t s0 = AV1G_HIP_CHECK(hipFuncGetAttributes(&a, reinterpret_cast<const void *>(k_recon<0, 10>))) == hipSuccess ? a.localSizeBytes : 0;
    const size_t s1 = AV1G_HIP_CHECK(hipFuncGetAttributes(&ap, reinterpret_cast<const void *>(k_recon_persist<0, 10>))) == hipSuccess ? ap.localSizeBytes : 0;
    return s0 > s1 ? s0 : s1;
}
