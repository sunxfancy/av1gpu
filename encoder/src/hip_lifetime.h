#pragma once

// Host-side lifetime rules shared with the CPU fault-injection test.
// HIP success is zero. A failing create may have written an invalid handle.
namespace av1gpu {
template<class Handle, class Create>
auto acquireHip(Handle &owner, Create create) {
    Handle candidate{};
    auto rc = create(&candidate);
    if (rc == 0) owner = candidate;
    return rc;
}

// The high-priority stream has already been given work. Preserve the first
// error even if a synchronous drain makes reclamation safe on the error path.
template<class Record, class Wait, class Drain, class Status>
auto rejoinRecon(Record record, Wait wait, Drain drain, Status &drainStatus, bool &unjoined) {
    auto rc = record();
    if (rc == 0) rc = wait();
    if (rc != 0) drainStatus = drain();
    unjoined = rc != 0 && drainStatus != 0;
    return rc;
}
}  // namespace av1gpu
