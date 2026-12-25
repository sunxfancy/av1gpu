#ifndef AV1G_GPU_RUNTIME_H
#define AV1G_GPU_RUNTIME_H

#if defined(AV1GPU_USE_HIP)
#include <hip/hip_runtime.h>
typedef hipStream_t av1g_gpu_stream;
typedef hipEvent_t av1g_gpu_event;
#else
#include <cuda_runtime.h>
typedef cudaStream_t av1g_gpu_stream;
typedef cudaEvent_t av1g_gpu_event;
#endif

#endif
