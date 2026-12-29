#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <utility>

namespace av1gpu {

// The encoder synchronizes before publishing records. Until pop(), disposal
// belongs to the producer stream. Once claimed, only the entropy stream may
// still have readers. gp_dev_records_free clears both owning pointers.
template<class Records, class Stream>
struct EntropyRecords {
    Records dev, adev;
    explicit EntropyRecords(Stream producer) : stream(producer) {}
    EntropyRecords(const EntropyRecords &) = delete;
    EntropyRecords &operator=(const EntropyRecords &) = delete;
    void claim(Stream consumer) { stream = consumer; }
    void releaseColor() { release(dev); }
    void releaseAlpha() { release(adev); }
    ~EntropyRecords() {
        releaseColor();
        releaseAlpha();
    }

private:
    Stream stream;
    void release(Records &r) {
        if (r.pool || r.maps) gp_dev_records_free(r, stream);
    }
};

template<class Job>
class EntropyQueue {
    using Owner = std::unique_ptr<Job>;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Owner> pending;
    bool closed = false;
    std::atomic<bool> stopped{false};

public:
    bool cancelled() const { return stopped.load(); }

    bool push(Owner job) {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return closed || pending.size() < 3; });
        if (closed) return false;  // lock is released before the job parameter
        pending.push_back(std::move(job));
        lock.unlock();
        cv.notify_all();
        return true;
    }

    template<class Stream>
    Owner pop(Stream consumer) {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return closed || !pending.empty(); });
        if (pending.empty()) return {};
        auto job = std::move(pending.front());
        pending.pop_front();
        lock.unlock();
        cv.notify_all();
        job->claim(consumer);
        return job;
    }

    // Normal EOF drains the queue. Cancellation must also work if no
    // consumer ever acquired a stream. Never run a HIP deleter under mu.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mu);
            closed = true;
        }
        cv.notify_all();
    }

    bool cancel() {
        std::deque<Owner> abandoned;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (stopped.exchange(true)) return false;
            closed = true;
            abandoned.swap(pending);
        }
        cv.notify_all();
        return true;
    }
};

}  // namespace av1gpu
