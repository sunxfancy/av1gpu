#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
namespace av1g_hip {
// Enabled before the CLI starts its workers. Library callers retain their return-code contract.
inline bool fail_fast = false;
inline thread_local std::string batch = "setup / no batch";
inline hipError_t checked(hipError_t error, const char *call, const char *file, int line) {
    if (error != hipSuccess && fail_fast) {
        static std::mutex failure;
        std::lock_guard<std::mutex> lock(failure);
        std::fprintf(stderr, "fatal HIP %d (%s): %s at %s:%d; batch=%s\n",
                     (int)error, hipGetErrorString(error), call, file, line, batch.c_str());
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }
    return error;
}
// A capability probe may fall back only for a documented, expected result.
inline thread_local hipError_t probe_error = hipSuccess;
inline hipError_t probe(hipError_t value, hipError_t expected, const char *call, const char *file, int line) {
    probe_error = value == expected ? value : hipSuccess;
    return value == expected ? value : checked(value, call, file, line);
}
inline hipError_t last(const char *file, int line) {
    const auto value = hipGetLastError();
    const auto expected = probe_error;
    probe_error = hipSuccess;
    return value == expected ? value : checked(value, "hipGetLastError", file, line);
}
inline void launched(hipStream_t, const char *kernel, const char *file, int line) {
    if (!fail_fast) return;
    (void)checked(hipPeekAtLastError(), kernel, file, line);
}
}
#define AV1G_HIP_CHECK(...) av1g_hip::checked((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
#define AV1G_HIP_LAUNCHED(name, stream) av1g_hip::launched(stream, name, __FILE__, __LINE__)

#define AV1G_HIP_PROBE(expected, ...) av1g_hip::probe((__VA_ARGS__), expected, #__VA_ARGS__, __FILE__, __LINE__)
