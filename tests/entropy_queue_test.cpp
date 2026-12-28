#include "../encoder/src/entropy_queue.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
void checkAt(bool ok, int line, const char *expr) {
    if (!ok) {
        std::fprintf(stderr, "entropy ownership invariant failed at line %d: %s\n", line, expr);
        std::abort();
    }
}
#define check(expr) checkAt((expr), __LINE__, #expr)

struct Stream {
    std::atomic<int> released{0};
    std::atomic<bool> alive{true};
};
struct Records {
    bool pool = false, maps = false;
};
void gp_dev_records_free(Records &r, Stream *stream) {
    check(stream->alive && (r.pool || r.maps));
    stream->released += int(r.pool) + int(r.maps);
    r = {};
}

using Owner = av1gpu::EntropyRecords<Records, Stream *>;
struct Job : Owner {
    explicit Job(Stream *s) : Owner(s) { dev = adev = {true, true}; }
};
using Queue = av1gpu::EntropyQueue<Job>;
static_assert(!std::is_copy_constructible<Job>::value, "device records have one owner");

enum class Fault { None, Color, Alpha, BeforeColor, DuringColor };
void consume(Queue &q, Stream &ts, Fault fault) {
    auto j = q.pop(&ts);
    check(bool(j));
    if (fault == Fault::BeforeColor) {
        q.cancel();
        return;
    }
    if (fault == Fault::Color) q.cancel();
    if (fault == Fault::DuringColor) std::thread([&] { q.cancel(); }).join();
    j->releaseColor();
    if (j->adev.pool && !q.cancelled() && fault == Fault::Alpha) q.cancel();
    j->releaseAlpha();
    j->releaseColor();  // repeated cleanup and the destructor must be harmless
    j->releaseAlpha();
}

void testClaimed() {
    for (auto f : {Fault::None, Fault::Color, Fault::Alpha, Fault::BeforeColor, Fault::DuringColor}) {
        Stream s, ts;
        Queue q;
        check(q.push(std::make_unique<Job>(&s)));
        consume(q, ts, f);
        ts.alive = false;
        check(ts.released == 4 && s.released == 0);
        check(q.cancelled() == (f != Fault::None));
        q.close();
        check(!q.pop(&ts));
    }
    Stream s;
    {   // producer failed after color encode, before publishing alpha
        Job partial(&s);
        partial.adev = {};
    }
    check(s.released == 2);
}

void testNoConsumers() {
    Stream s, ts;
    Queue q;
    for (int i = 0; i < 3; ++i) check(q.push(std::make_unique<Job>(&s)));
    std::promise<void> started;
    auto waiting = std::async(std::launch::async, [&] {
        auto job = std::make_unique<Job>(&s);
        started.set_value();
        return q.push(std::move(job));
    });
    started.get_future().wait();
    std::atomic<int> first{0};
    std::vector<std::thread> failed;
    for (int i = 0; i < 3; ++i)
        failed.emplace_back([&] { if (q.cancel()) ++first; });
    for (auto &t : failed) t.join();
    check(!waiting.get() && first == 1);
    check(!q.cancel() && !q.pop(&ts) && s.released == 16);
    // A rejected push can destroy its by-value owner at the end of the full expression.
    check(!q.push(std::make_unique<Job>(&s)));
    check(s.released == 20);
}

void testRace(bool cancel) {
    Stream s, ts;
    Queue q;
    std::atomic<int> made{0}, claimed{0};
    std::vector<std::thread> consumers, producers;
    for (int i = 0; i < 3; ++i) {
        consumers.emplace_back([&] {
            while (auto job = q.pop(&ts)) {
                if (++claimed == 17 && cancel) q.cancel();
                job->releaseColor();
                std::this_thread::yield();
            }
        });
        producers.emplace_back([&] {
            for (int n = 0; n < 512; ++n) {
                ++made;
                if (!q.push(std::make_unique<Job>(&s))) break;
            }
        });
    }
    for (auto &t : producers) t.join();
    q.close();
    for (auto &t : consumers) t.join();
    ts.alive = s.alive = false;
    check(q.cancelled() == cancel);
    check(ts.released == 4 * claimed && s.released == 4 * (made - claimed));
    if (!cancel) check(claimed == 1536);
}
}  // namespace

int main() {
    testClaimed();
    for (int i = 0; i < 100; ++i) {
        testNoConsumers();
        testRace(false);
        testRace(true);
    }
    std::puts("PASS entropy queue: 5 fault scenarios and 300 threaded rounds");
}
