// per-thread pinned staging for device-to-host downloads.
// A cudaMemcpyAsync into PAGEABLE host memory is synchronous and (measured with nsys, 2026-10-02)
// keeps the driver busy while it waits for its stream, blocking other threads' launches/frees: the
// encoder, entropy and ingest threads serialised on it.  Downloads go into a pinned arena instead:
// stage() enqueues the copy, flush() synchronises the stream (blocking sync, no lock held) and copies
// every staged block to its destination.
#ifndef GP_PINNED_H
#define GP_PINNED_H
#include "av1g/gpu_runtime.h"
#include <cstring>
#include <mutex>
#include <vector>

#if defined(AV1GPU_USE_HIP)
#include "av1g/hip_check.h"
#include "av1g/hip_workspace.h"
#define GP_PINNED_HOST_FREE(...) AV1G_HIP_CHECK(hipHostFree(__VA_ARGS__))
#define GP_PINNED_HOST_MALLOC(...) AV1G_HIP_CHECK(hipHostMalloc(__VA_ARGS__))
#define GP_PINNED_HOST_MALLOC_DEFAULT hipHostMallocDefault
#define GP_PINNED_MEMCPY_ASYNC(...) AV1G_HIP_CHECK(hipMemcpyAsync(__VA_ARGS__))
#define GP_PINNED_MEMCPY_DEVICE_TO_HOST hipMemcpyDeviceToHost
#define GP_PINNED_MEMCPY2DASYNC(...) AV1G_HIP_CHECK(hipMemcpy2DAsync(__VA_ARGS__))
#define GP_PINNED_STREAM_SYNCHRONIZE(...) AV1G_HIP_CHECK(av1g_hip::synchronize(__VA_ARGS__))
#define GP_PINNED_SUCCESS hipSuccess
#else
#define GP_PINNED_HOST_FREE cudaFreeHost
#define GP_PINNED_HOST_MALLOC cudaHostAlloc
#define GP_PINNED_HOST_MALLOC_DEFAULT cudaHostAllocDefault
#define GP_PINNED_MEMCPY_ASYNC cudaMemcpyAsync
#define GP_PINNED_MEMCPY_DEVICE_TO_HOST cudaMemcpyDeviceToHost
#define GP_PINNED_MEMCPY2DASYNC cudaMemcpy2DAsync
#define GP_PINNED_STREAM_SYNCHRONIZE cudaStreamSynchronize
#define GP_PINNED_SUCCESS cudaSuccess
#endif


// buffers of threads that exited, freed by gp_pinned_free_exited() once no other thread has GPU work: the first
// encoder thread to finish a batch run freed its buffer while the others still encoded (nsys, L4: a 0.46 s
// cudaFreeHost that drained the GPU, with every other thread's launches blocked behind it)
struct GpPinnedExited {
    std::mutex mu;
    std::vector<uint8_t *> bufs;
};
inline GpPinnedExited &gp_pinned_exited() {
    static GpPinnedExited *e = new GpPinnedExited;   // never destroyed: thread-exit destructors may run at process exit
    return *e;
}
inline void gp_pinned_free_exited() {
    GpPinnedExited &e = gp_pinned_exited();
    std::lock_guard<std::mutex> lk(e.mu);
    for (uint8_t *q : e.bufs) GP_PINNED_HOST_FREE(q);
    e.bufs.clear();
}

struct GpPinnedStage {
    struct Item { void *dst; size_t off, n; };
    uint8_t *p = nullptr;
    size_t cap = 0, used = 0;
    std::vector<Item> items;
    // outgrown buffers are kept until thread exit: cudaFreeHost synchronises the whole device (nsys: 0.4-0.5 s
    // calls mid-run that drained the GPU while other threads waited on the driver)
    std::vector<uint8_t *> retired;
    ~GpPinnedStage() {
        GpPinnedExited &e = gp_pinned_exited();
        std::lock_guard<std::mutex> lk(e.mu);
        if (p) e.bufs.push_back(p);
        e.bufs.insert(e.bufs.end(), retired.begin(), retired.end());
    }
    // Earlier copies may still target p. Drop their caller-owned destinations
    // and retire the buffer until the existing end-of-run cleanup.
    int abandon(int error) {
        items.clear();
        if (p) retired.push_back(p);
        p = nullptr;
        cap = used = 0;
        return error;
    }
    // returns non-zero on CUDA error
    int stage(void *dst, const void *src, size_t n, av1g_gpu_stream st) {
        if (!n) return 0;
        const size_t need = ((used + 255) & ~(size_t)255) + n;
        if (need > cap) {
            if (int e = flush(st)) return e;
            size_t nc = cap ? cap : (size_t)4 << 20;
            while (nc < n + 256) nc *= 2;
            if (p) retired.push_back(p);
            p = nullptr; cap = 0;
            if (GP_PINNED_HOST_MALLOC((void **)&p, nc, GP_PINNED_HOST_MALLOC_DEFAULT) != GP_PINNED_SUCCESS) return 1;
            cap = nc;
        }
        used = (used + 255) & ~(size_t)255;
        const auto err = GP_PINNED_MEMCPY_ASYNC(p + used, src, n, GP_PINNED_MEMCPY_DEVICE_TO_HOST, st);
        if (err != GP_PINNED_SUCCESS) return abandon((int)err);
        items.push_back({dst, used, n});
        used += n;
        return 0;
    }
    int stage2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t w, size_t h, av1g_gpu_stream st) {
        // packed rows (dpitch == w) only: one staged block
        if (dpitch != w) return abandon(1);
        if (!w || !h) return 0;
        const size_t n = w * h;
        const size_t need = ((used + 255) & ~(size_t)255) + n;
        if (need > cap) {
            if (int e = flush(st)) return e;
            size_t nc = cap ? cap : (size_t)4 << 20;
            while (nc < n + 256) nc *= 2;
            if (p) retired.push_back(p);
            p = nullptr; cap = 0;
            if (GP_PINNED_HOST_MALLOC((void **)&p, nc, GP_PINNED_HOST_MALLOC_DEFAULT) != GP_PINNED_SUCCESS) return 1;
            cap = nc;
        }
        used = (used + 255) & ~(size_t)255;
        const auto err = GP_PINNED_MEMCPY2DASYNC(p + used, w, src, spitch, w, h, GP_PINNED_MEMCPY_DEVICE_TO_HOST, st);
        if (err != GP_PINNED_SUCCESS) return abandon((int)err);
        items.push_back({dst, used, n});
        used += n;
        return 0;
    }
    int flush(av1g_gpu_stream st) {
        if (items.empty()) { used = 0; return 0; }
        const auto err = GP_PINNED_STREAM_SYNCHRONIZE(st);
        if (err != GP_PINNED_SUCCESS) return abandon((int)err);
        for (const Item &it : items) memcpy(it.dst, p + it.off, it.n);
        items.clear();
        used = 0;
        return 0;
    }
};

inline GpPinnedStage &gp_pinned() {
    static thread_local GpPinnedStage s;
    return s;
}
#undef GP_PINNED_HOST_FREE
#undef GP_PINNED_HOST_MALLOC
#undef GP_PINNED_HOST_MALLOC_DEFAULT
#undef GP_PINNED_MEMCPY_ASYNC
#undef GP_PINNED_MEMCPY_DEVICE_TO_HOST
#undef GP_PINNED_MEMCPY2DASYNC
#undef GP_PINNED_STREAM_SYNCHRONIZE
#undef GP_PINNED_SUCCESS
#endif
