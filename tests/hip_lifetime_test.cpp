#include "../encoder/src/hip_lifetime.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "HIP lifetime invariant failed\n");
        std::abort();
    }
}

// A failed API may have modified its output. The owner must never see it.
void testCreate() {
    int handle = 0;
    check(av1gpu::acquireHip(handle, [](int *p) { *p = -1; return 77; }) == 77);
    check(handle == 0);
    check(av1gpu::acquireHip(handle, [](int *p) { *p = 5; return 0; }) == 0);
    check(handle == 5);
}

void testReturnEdge(int recordError, int waitError, int drainError) {
    bool unjoined = true;
    int drain = 0;
    std::vector<int> calls;
    auto rc = av1gpu::rejoinRecon(
        [&] { calls.push_back(1); return recordError; },
        [&] { calls.push_back(2); return waitError; },
        [&] { calls.push_back(3); return drainError; },
        drain, unjoined);
    check(rc == (recordError ? recordError : waitError));
    check(unjoined == (rc && drainError));
    check(drain == (rc ? drainError : 0));
    if (recordError) check(calls == std::vector<int>({1, 3}));
    else if (waitError) check(calls == std::vector<int>({1, 2, 3}));
    else check(calls == std::vector<int>({1, 2}));
}
}  // namespace

int main() {
    testCreate();
    for (int record : {0, 7})
        for (int wait : {0, 8})
            for (int drain : {0, 9})
                testReturnEdge(record, wait, drain);
    std::puts("PASS HIP handle acquisition and recon completion rules");
}
