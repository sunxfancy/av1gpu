#pragma once
#include <stdint.h>
#include <hip/hip_runtime.h>

// A single-device batch CLI session. Start before creating any workers,
// finish after all joins and stream teardown. Library users retain HIP SOMA.
namespace av1g_hip {
bool workspaceActive();
// Optional, fixed pool only. A miss never grows the pool or calls HIP.
uint8_t *tryReserve(size_t bytes);
hipError_t trimCompleted(void *ptr, size_t keep);
hipError_t startWorkspace();
hipError_t finishWorkspace(bool success);
hipError_t allocate(void **ptr, size_t bytes, hipStream_t stream);
template<class T> hipError_t allocate(T **ptr, size_t bytes, hipStream_t stream) {
    void *p = nullptr;
    auto rc = allocate(&p, bytes, stream);
    if (rc == hipSuccess) *ptr = static_cast<T *>(p);
    return rc;
}
hipError_t retire(void *ptr, hipStream_t stream);
hipError_t releaseCompleted(void *ptr);
hipError_t synchronize(hipStream_t stream);
hipError_t drainRetired(hipStream_t stream);
hipError_t checkWorkspace(int qindex, bool report);
hipError_t destroyStream(hipStream_t stream);
} // namespace av1g_hip
