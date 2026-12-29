#include "../av1core/src/hip_entropy_checks.h"
#include "../ingest/src/hip_ingest_state.h"
#include <cstdio>
#include <cstdlib>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

int main() {
    using namespace av1g_gpu;
    auto device = [](int *d) { *d = 1; return 0; };
    for (int lanes : {16, 32, 64, 128}) {
        auto width = [=](int *w, int id) { CHECK(id == 1); *w = lanes; return 0; };
        CHECK(entropyThreads(device, width) == ((lanes == 32 || lanes == 64) ? 3 * lanes : 0));
    }
    CHECK(!entropyThreads([](int *) { return 1; }, [](int *, int) { std::abort(); return 0; }));
    CHECK(!entropyThreads(device, [](int *w, int) { *w = 32; return 999; }));

    struct Status { uint64_t symbols, symbolCapacity, bytes; } s{80, 100, 4};
    struct Result {
        const void *result, *status, *tileOffset, *bytes;
        uint32_t nTiles;
        size_t resultBytes;
        std::vector<uint32_t> frameTile0;
    } r{&s, &s, &s, &s, 2, sizeof(s) + 24, {0, 1, 2}};
    CHECK(validLayout(r, 2, sizeof(s)));
    r.frameTile0[1] = 0;
    CHECK(!validLayout(r, 2, sizeof(s)));
    r.frameTile0[1] = 1;
    r.resultBytes--;
    CHECK(!validLayout(r, 2, sizeof(s)));
    CHECK(validCounters(s, 0, 2, 562, false));
    CHECK(!validCounters(s, 99, 2, 562, false));
    CHECK(!validCounters(s, 0, 2, 561, false));
    s.bytes = 563;
    CHECK(!validCounters(s, 0, 2, 562, false));
    s.symbols = 101;
    CHECK(validCounters(s, 0, 2, 562, true));
    CHECK(!validCounters(s, 0, 2, 562, false));
    s.symbols = uint64_t(UINT32_MAX) + 1;
    CHECK(!validCounters(s, 0, 2, 562, true));
    CHECK(validOffsets<uint64_t>({0, 2, 4}, 2, 4));
    CHECK(!validOffsets<uint64_t>({0, 0, 4}, 2, 4));
    CHECK(!validOffsets<uint64_t>({0, 4, 4}, 2, 4));
    CHECK(!validOffsets<uint64_t>({0, 5, 4}, 2, 4));
    CHECK(!validOffsets<uint64_t>({1, 2, 4}, 2, 4));
    CHECK(!validOffsets<uint64_t>({0, 2, 4}, 2, 5));
    CHECK(!validOffsets<uint64_t>({}, 0, 0));

    for (int fail = 0; fail <= 4; ++fail) {
        std::vector<int> handles, released;
        int next = 0;
        const bool ok = ingest::createStreams(handles, 4,
            [&](int *s) { *s = next; return next++ == fail ? 1 : 0; },
            [&](int s) { released.push_back(s); });
        CHECK(ok == (fail == 4));
        if (ok) {
            CHECK(handles.size() == 4 && released.empty());
        } else {
            CHECK(handles.empty() && int(released.size()) == fail);
            for (int j = 0; j < fail; ++j) CHECK(released[j] == fail-1-j);
        }
    }
    ingest::ArenaPeak peak;
    std::atomic<bool> start{false};
    std::thread writer([&] {
        while (!start.load()) std::this_thread::yield();
        for (size_t i = 1; i <= 100000; ++i) { peak.record(i); peak.record(i / 2); }
    });
    size_t last = 0;
    start.store(true);
    for (int i = 0; i < 100000; ++i) {
        const auto v = peak.get();
        CHECK(last <= v && v <= 100000);
        last = v;
    }
    writer.join();
    CHECK(peak.get() == 100000);
    std::puts("PASS wave size, entropy layout, tile bounds, stream rollback and concurrent peak reads");
}
