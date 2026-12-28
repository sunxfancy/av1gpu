#include "av1g/hip_workspace.h"
#include "av1g/hip_check.h"
#include "av1g/hip_pool.h"
#include <algorithm>
#include <memory>
#include <vector>

namespace av1g_hip {
namespace {
constexpr size_t MiB = 1024 * 1024;
struct Workspace {
    Pool pool;
    std::mutex growth;
    std::vector<void *> slabs;
    size_t next = 128 * MiB;
    size_t budget = 0;

    // Only cold misses visit the growth lock. No HIP call holds Pool's
    // lock and no completion, retirement or ordinary hit needs growth.
    hipError_t grow(size_t need) {
        if (!slabs.empty()) {
            std::fprintf(stderr, "HIP fixed workspace exhausted: request=%zu bytes\n", need);
            return hipErrorOutOfMemory;
        }
        const auto remaining = budget - pool.stats().reserved;
        if (need > remaining) {
            std::fprintf(stderr, "HIP workspace exhausted: request=%zu remaining=%zu\n", need, remaining);
            return hipErrorOutOfMemory;
        }
        size_t bytes = std::min(remaining, std::max(next, need));
        void *slab = nullptr;
        auto rc = AV1G_HIP_CHECK(hipMalloc(&slab, bytes));
        if (rc != hipSuccess) return rc;
        slabs.push_back(slab);
        if (!pool.add(reinterpret_cast<Pool::Address>(slab), bytes)) return hipErrorInvalidValue;
        if (next < 512 * MiB) next *= 2;
        return hipSuccess;
    }
};
// Published once before thread creation, withdrawn only after all joins.
std::unique_ptr<Workspace> ws;
Pool::Address key(const void *p) { return reinterpret_cast<Pool::Address>(p); }
} // namespace

bool workspaceActive() { return ws != nullptr; }

hipError_t startWorkspace() {
    if (ws) return hipErrorInvalidValue;
    size_t available = 0, total = 0;
    auto rc = AV1G_HIP_CHECK(hipMemGetInfo(&available, &total));
    if (rc != hipSuccess) return rc;
    auto w = std::make_unique<Workspace>();
    // Leave room for HIP, decoder surfaces and other users of the device.
    w->budget = (available - available / 8) / MiB * MiB;
    if (!w->budget) return hipErrorOutOfMemory;
    // Reserve before starting workers. Never grow a live batch workspace.
    constexpr size_t defaultMiB = 8192;
    const char *raw = std::getenv("GP_HIP_WORKSPACE_MIB");
    char *end = nullptr;
    const auto size = raw ? std::strtoull(raw, &end, 10) : defaultMiB;
    if (size < 128 || size > defaultMiB || (raw && *end)) {
        std::fprintf(stderr, "GP_HIP_WORKSPACE_MIB must be between 128 and 8192\n");
        return hipErrorInvalidValue;
    }
    if (available / 2 < size * MiB) {
        std::fprintf(stderr, "HIP workspace requires twice its size in free device memory "
                             "(requested %llu MiB, available %zu MiB). Set GP_HIP_WORKSPACE_MIB to a smaller size.\n",
                     static_cast<unsigned long long>(size), available / MiB);
        return hipErrorOutOfMemory;
    }
    rc = w->grow(size * MiB);
    if (rc != hipSuccess) {
        for (auto p : w->slabs) AV1G_HIP_CHECK(hipFree(p));
        return rc;
    }
    ws = std::move(w);
    return hipSuccess;
}

uint8_t *tryReserve(size_t bytes) {
    return ws ? reinterpret_cast<uint8_t *>(ws->pool.take(bytes)) : nullptr;
}

hipError_t trimCompleted(void *ptr, size_t keep) {
    return ws && ws->pool.trim(key(ptr), keep) ? hipSuccess : hipErrorInvalidValue;
}

hipError_t allocate(void **ptr, size_t bytes, hipStream_t stream) {
    if (!ws) return AV1G_HIP_CHECK(hipMallocAsync(ptr, bytes, stream));
    if (!ptr) return hipErrorInvalidValue;
    *ptr = nullptr;
    if (!bytes) return hipSuccess;
    const size_t n = Pool::rounded(bytes);
    if (!n) return hipErrorOutOfMemory;
    auto addr = ws->pool.take(n);
    while (!addr) {
        std::lock_guard<std::mutex> lock(ws->growth);
        addr = ws->pool.take(n);
        if (addr) break;
        auto rc = ws->grow(n);
        if (rc != hipSuccess) return rc;
        addr = ws->pool.take(n);
    }
    *ptr = reinterpret_cast<void *>(addr);
    return hipSuccess;
}

hipError_t retire(void *ptr, hipStream_t stream) {
    if (!ws) return AV1G_HIP_CHECK(hipFreeAsync(ptr, stream));
    return !ptr || ws->pool.retire(key(ptr), key(stream)) ? hipSuccess : hipErrorInvalidValue;
}

hipError_t releaseCompleted(void *ptr) {
    if (!ws) return AV1G_HIP_CHECK(hipFree(ptr));
    return !ptr || ws->pool.done(key(ptr)) ? hipSuccess : hipErrorInvalidValue;
}

hipError_t synchronize(hipStream_t stream) {
    const auto ticket = ws ? ws->pool.cutoff() : 0;
    const auto rc = AV1G_HIP_CHECK(hipStreamSynchronize(stream));
    if (rc == hipSuccess && ws) ws->pool.complete(key(stream), ticket);
    return rc;
}

hipError_t drainRetired(hipStream_t stream) {
    hipError_t rc = hipSuccess;
    if (ws) ws->pool.drainRetired(key(stream), [&] {
        rc = AV1G_HIP_CHECK(hipStreamSynchronize(stream));
        return rc == hipSuccess;
    });
    return rc;
}

// The next quality pass reuses this slab. Check after all owners have exited.
hipError_t checkWorkspace(int qindex, bool report) {
    if (!ws) return hipSuccess;
    const auto s = ws->pool.stats();
    const bool busy = s.live || s.pending || s.used;
    if (report || busy)
        std::fprintf(stderr, "HIP workspace q=%d requests=%zu reserved=%zu peak=%zu used=%zu live=%zu pending=%zu\n",
                     qindex, s.requests, s.reserved, s.peak, s.used, s.live, s.pending);
    return busy ? hipErrorInvalidValue : hipSuccess;
}

hipError_t destroyStream(hipStream_t stream) {
    if (ws) ws->pool.forget(key(stream));
    return AV1G_HIP_CHECK(hipStreamDestroy(stream));
}

hipError_t finishWorkspace(bool success) {
    if (!ws) return hipSuccess;
    // No more submissions. This is the only extra fence, once per CLI
    // invocation. Never release a slab when completion cannot be proven.
    auto rc = AV1G_HIP_CHECK(hipDeviceSynchronize());
    if (rc != hipSuccess) return rc;
    const auto s = ws->pool.stats();
    if (s.live || s.pending || s.used)
        std::fprintf(stderr, "HIP workspace requests=%zu slabs=%zu reserved=%zu peak=%zu live=%zu pending_at_drain=%zu\n",
                     s.requests, ws->slabs.size(), s.reserved, s.peak, s.live, s.pending);
    while (!ws->slabs.empty()) {
        rc = AV1G_HIP_CHECK(hipFree(ws->slabs.back()));
        if (rc != hipSuccess) return rc;
        ws->slabs.pop_back();
    }
    ws.reset();
    return success && (s.live || s.pending || s.used) ? hipErrorInvalidValue : hipSuccess;
}
} // namespace av1g_hip
