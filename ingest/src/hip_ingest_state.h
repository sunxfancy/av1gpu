#pragma once
#include <atomic>
#include <cstddef>
#include <vector>

namespace ingest {
// Stream creation is transactional. A failing API may still write a handle.
template<class Handle, class Create, class Destroy>
bool createStreams(std::vector<Handle> &streams, size_t count, Create create, Destroy destroy) {
    if (!streams.empty()) return false;
    streams.reserve(count);
    while (streams.size() < count) {
        Handle s{};
        if (create(&s) != 0) {
            while (!streams.empty()) {
                destroy(streams.back());
                streams.pop_back();
            }
            return false;
        }
        streams.push_back(s);
    }
    return true;
}

// Arena writers already hold the arena mutex. Stats readers use a different
// mutex and only need the value, not publication of any associated storage.
class ArenaPeak {
    std::atomic<size_t> value_{0};
public:
    void record(size_t bytes) {
        if (bytes > get()) value_.store(bytes, std::memory_order_relaxed);
    }
    size_t get() const { return value_.load(std::memory_order_relaxed); }
};
} // namespace ingest
