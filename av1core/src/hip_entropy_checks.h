#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace av1g_gpu {
// Rc64 uses three independent waves. Never launch with a guessed width.
template<class GetDevice, class GetWidth>
int entropyThreads(GetDevice device, GetWidth width) {
    int id = -1, lanes = 0;
    if (device(&id) != 0 || width(&lanes, id) != 0 || (lanes != 32 && lanes != 64)) return 0;
    return 3 * lanes;
}

template<class T>
bool validOffsets(const std::vector<T> &off, uint64_t count, uint64_t end) {
    return count && off.size() == count + 1 && off.front() == 0 && off.back() == end &&
           std::adjacent_find(off.begin(), off.end(), std::greater_equal<T>()) == off.end();
}

template<class Result>
bool validLayout(const Result &r, uint32_t frames, size_t statusBytes) {
    return r.result && r.status && r.tileOffset && r.bytes && r.nTiles &&
           r.resultBytes == statusBytes + (uint64_t(r.nTiles) + 1) * sizeof(uint64_t) &&
           validOffsets(r.frameTile0, frames, r.nTiles);
}

// During an overflow retry only the symbol counts are defined.
template<class Status>
bool validCounters(const Status &s, uint64_t requested, uint32_t tiles, uint64_t capacity, bool retry) {
    return s.symbolCapacity && s.symbols <= UINT32_MAX && (!requested || requested == s.symbolCapacity) &&
           s.symbolCapacity / 2 + 256ull * tiles == capacity &&
           retry == (s.symbols > s.symbolCapacity) &&
           (retry || (s.bytes >= tiles && s.bytes <= capacity && s.bytes <= std::vector<uint8_t>().max_size()));
}
} // namespace av1g_gpu
