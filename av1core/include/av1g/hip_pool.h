#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <unordered_map>

namespace av1g_hip {

// Host metadata only. Addresses never leave their original slab. A retirement
// belongs to the LAST consumer, which can differ from the allocating stream.
class Pool {
public:
    using Address = std::uintptr_t;
    using Ticket = std::uint64_t;
    struct Stats {
        size_t reserved = 0, used = 0, peak = 0, live = 0, pending = 0, requests = 0;
    };
    static constexpr size_t alignment = 256;
    static size_t rounded(size_t n) {
        return (n + alignment - 1) & ~(alignment - 1); // wraps to zero on overflow
    }

    bool add(Address base, size_t bytes) {
        std::lock_guard<std::mutex> guard(lock_);
        if (!base || base % alignment || !bytes || bytes % alignment || base + bytes < base) return false;
        auto next = blocks_.lower_bound(base);
        if (next != blocks_.end() && base + bytes > next->first) return false;
        if (next != blocks_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second.size > base) return false;
        }
        insert(base, bytes, base);
        stats_.reserved += bytes;
        return true;
    }

    Address take(size_t bytes) {
        const size_t n = rounded(bytes);
        if (!n) return 0;
        std::lock_guard<std::mutex> guard(lock_);
        auto fit = sizes_.lower_bound(n);
        if (fit == sizes_.end()) return 0;
        const auto addr = fit->second;
        auto &b = blocks_.find(addr)->second;
        sizes_.erase(fit);
        if (b.size > n) insert(addr + n, b.size - n, b.slab);
        b.size = n;
        b.state = Live;
        stats_.used += n;
        if (stats_.peak < stats_.used) stats_.peak = stats_.used;
        ++stats_.requests;
        ++stats_.live;
        return addr;
    }

    // After a successful fence, return only the unused suffix of a live
    // reservation. Keep the original address and its sole owner unchanged.
    bool trim(Address addr, size_t keep) {
        const size_t n = rounded(keep);
        std::lock_guard<std::mutex> guard(lock_);
        auto i = blocks_.find(addr);
        if (!n || i == blocks_.end() || i->second.state != Live || n > i->second.size) return false;
        if (n == i->second.size) return true;
        auto tail = blocks_.emplace(addr + n, Block{i->second.size - n, i->second.slab, Live, {}});
        if (!tail.second) return false;
        i->second.size = n;
        recycle(tail.first);
        return true;
    }

    // Only for ownership which already has a successful completion proof.
    bool done(Address addr) {
        std::lock_guard<std::mutex> guard(lock_);
        auto i = blocks_.find(addr);
        if (i == blocks_.end() || i->second.state != Live) return false;
        --stats_.live;
        recycle(i);
        return true;
    }

    bool retire(Address addr, Address stream) {
        std::lock_guard<std::mutex> guard(lock_);
        auto i = blocks_.find(addr);
        if (i == blocks_.end() || i->second.state != Live) return false;
        queues_[stream].push_back({++seq_, addr});
        i->second.state = Pending;
        --stats_.live;
        ++stats_.pending;
        return true;
    }

    // Take the cutoff BEFORE the HIP wait. Never hold the metadata lock across
    // HIP. A failed wait proves nothing. A later successful wait covers it.
    Ticket cutoff() const {
        std::lock_guard<std::mutex> guard(lock_);
        return seq_;
    }
    // Called by the stream owner when there may be no subsequent encode.
    // Capture the retirement boundary before waiting, without holding lock_.
    template<class Wait>
    bool drainRetired(Address stream, Wait wait) {
        Ticket ticket;
        {
            std::lock_guard<std::mutex> guard(lock_);
            if (!queues_.count(stream)) return true;
            ticket = seq_;
        }
        if (!wait()) return false;
        complete(stream, ticket);
        return true;
    }
    void complete(Address stream, Ticket cutoff) {
        std::lock_guard<std::mutex> guard(lock_);
        auto i = queues_.find(stream);
        if (i == queues_.end()) return;
        auto &q = i->second;
        while (!q.empty() && q.front().seq <= cutoff) {
            recycle(blocks_.find(q.front().addr));
            --stats_.pending;
            q.pop_front();
        }
        if (q.empty()) queues_.erase(i);
    }
    void forget(Address stream) {
        // Stream destruction is not a fence. Quarantine outstanding blocks
        // until device drain, even if the driver reuses the stream handle.
        std::lock_guard<std::mutex> guard(lock_);
        queues_.erase(stream);
    }
    Stats stats() const {
        std::lock_guard<std::mutex> guard(lock_);
        return stats_;
    }

private:
    enum State { Free, Live, Pending };
    using Sizes = std::multimap<size_t, Address>;
    struct Block { size_t size; Address slab; State state; Sizes::iterator entry; };
    struct Retired { Ticket seq; Address addr; };
    using Blocks = std::map<Address, Block>;
    Blocks blocks_;
    Sizes sizes_;
    std::unordered_map<Address, std::deque<Retired>> queues_;
    mutable std::mutex lock_;
    Ticket seq_ = 0;
    Stats stats_;

    void insert(Address addr, size_t n, Address slab) {
        blocks_.emplace(addr, Block{n, slab, Free, sizes_.emplace(n, addr)});
    }
    void recycle(Blocks::iterator i) {
        stats_.used -= i->second.size;
        auto join = [&](Blocks::iterator left, Blocks::iterator right) {
            return left->second.slab == right->second.slab &&
                   left->first + left->second.size == right->first;
        };
        auto next = std::next(i);
        if (next != blocks_.end() && next->second.state == Free && join(i, next)) {
            sizes_.erase(next->second.entry);
            i->second.size += next->second.size;
            blocks_.erase(next);
        }
        if (i != blocks_.begin()) {
            auto prev = std::prev(i);
            if (prev->second.state == Free && join(prev, i)) {
                sizes_.erase(prev->second.entry);
                prev->second.size += i->second.size;
                blocks_.erase(i);
                i = prev;
            }
        }
        i->second.state = Free;
        i->second.entry = sizes_.emplace(i->second.size, i->first);
    }
};

// Private to a single encode. Only the backing pages are returned to Pool.
// Keep transferred records and maps outside this allocator.
class ScratchPage {
public:
    static constexpr size_t bytes = 512 * 1024;
    static constexpr size_t small = bytes / 2;
    Pool::Address take(size_t n) {
        n = Pool::rounded(n);
        if (!n || n > small || n > left_) return 0;
        const auto addr = cursor_;
        cursor_ += n;
        left_ -= n;
        return addr;
    }
    void reset(Pool::Address base) {
        cursor_ = base;
        left_ = base ? bytes : 0;
    }
private:
    Pool::Address cursor_ = 0;
    size_t left_ = 0;
};
} // namespace av1g_hip
