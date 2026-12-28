#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class AmfJpeg {
public:
    AmfJpeg();
    ~AmfJpeg();
    bool open(const char luid[8]);
    bool decode(const uint8_t *jpeg, size_t size, int width, int height,
                std::vector<uint8_t> (&planes)[3]);
private:
    struct State;
    std::unique_ptr<State> state;
};
