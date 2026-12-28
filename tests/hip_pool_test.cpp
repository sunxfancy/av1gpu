#include "../av1core/include/av1g/hip_pool.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
using av1g_hip::Pool;

int main() {
    av1g_hip::ScratchPage page;
    CHECK(!page.take(1));
    page.reset(4096);
    CHECK(!page.take(SIZE_MAX) && !page.take(page.small + 1));
    CHECK(page.take(1) == 4096 && page.take(255) == 4096 + 256);
    CHECK(page.take(page.small) == 4096 + 512);
    CHECK(!page.take(page.small) && page.take(page.small - 512) == 4096 + 512 + page.small);
    CHECK(!page.take(1));
    page.reset(0);
    CHECK(!page.take(1));
    Pool p;
    CHECK(p.add(256, 1024) && p.add(1280, 1024));
    CHECK(!p.add(512, 256) && !p.add(4097, 256));
    CHECK(!p.take(0) && !p.take(SIZE_MAX) && !p.take(1280));
    auto a = p.take(1), b = p.take(511), c = p.take(256);
    CHECK(a && b && c && b == a + 256 && c == b + 512);
    CHECK(!p.done(b + 256));
    CHECK(p.retire(a, 7) && !p.retire(a, 8) && !p.done(a));
    auto t = p.cutoff();
    CHECK(p.retire(b, 7));
    p.complete(8, t);
    CHECK(p.stats().pending == 2);
    p.complete(7, t);
    CHECK(p.stats().pending == 1 && p.take(256) == a);
    CHECK(p.retire(a, 7));
    p.complete(7, t);
    CHECK(p.stats().pending == 2);
    p.complete(7, p.cutoff());
    CHECK(p.done(c) && !p.done(c));
    CHECK(p.take(1024) && p.take(1024) && !p.take(1));

    Pool q;
    CHECK(q.add(256, 256) && q.retire(q.take(1), 1));
    q.forget(1);
    q.complete(1, q.cutoff());
    CHECK(!q.take(1));

    // Virtual addresses only. Hold three 48 MP jobs concurrently, each with
    // three 16 MP inputs. Hand records to a different consumer stream.
    Pool r;
    constexpr size_t mp = 1000000, capacity = size_t(4) << 30;
    CHECK(r.add(4096, capacity));
    std::atomic<int> ready{0};
    std::vector<std::thread> workers;
    for (int id = 1; id <= 3; ++id) workers.emplace_back([&, id] {
        for (int step = 0; step < 3000; ++step) {
            Pool::Address in[3];
            for (auto &x : in) { x = r.take(16 * mp * 2); CHECK(x); }
            auto temp = r.take(48 * mp * 8), out = r.take(48 * mp * 4);
            CHECK(temp && out);
            if (!step) {
                ++ready;
                while (ready.load() < 3) std::this_thread::yield();
            }
            for (auto x : in) CHECK(r.retire(x, id));
            CHECK(r.done(temp) && r.retire(out, 10 + id));
            r.complete(id, r.cutoff());
            r.complete(10 + id, r.cutoff());
        }
    });
    for (auto &w : workers) w.join();
    auto stats = r.stats();
    CHECK(stats.peak == 3 * 48 * mp * 14 && !stats.used && !stats.pending && !stats.live);
    CHECK(r.take(capacity) == 4096);
    std::printf("PASS virtual jobs=9000 requests=%zu peak=%zu\n", stats.requests, stats.peak);
}
