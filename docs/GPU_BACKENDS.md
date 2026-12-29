# GPU backend build guide

[简体中文](GPU_BACKENDS.zh-CN.md)

CUDA is the default. Select `-DAV1GPU_BACKEND=CPU` for the CPU libraries and tests.
Existing `-DAV1GPU_CUDA=OFF` builds remain supported. For AMD, select HIP
in a separate build directory. Both builds produce the same `av1gpu` CLI.

```sh
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-cuda --target av1gpu
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DAV1GPU_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip --target av1gpu
```

Set the architecture for the target GPU. HIP requires ROCm, hipCUB, rocPRIM,
JPEG, PNG, zlib and WebP development files. For optional baseline 4:2:0 JPEG hardware decode on Windows and Linux, set
`AMF_SDK_ROOT` to the AMD AMF SDK checkout before configuring. Install the AMD AMF
runtime on Linux. The decoder uses D3D11 on Windows and Vulkan on Linux. Missing
headers or an unavailable hardware decoder select the software JPEG path. On Windows
use a Visual Studio x64 developer shell, Ninja and AMD Clang for C, C++ and HIP.
For a relocated SDK, set `HIP_PLATFORM=amd`, point `ROCM_PATH` and `HIP_PATH`
at its root, and put its runtime DLLs and the image DLLs on the executable search path.
The default HIP reconstruction scheduler processes diagonals in dependency order.
Batch mode defaults to three encoding workers, a 48 MP encoding target and a
16 MP input target. HIP and CUDA use GPU entropy coding by default. Select
`--cpu-entropy` for the CPU writer. Set `GP_RC_PERSISTENT=1` to test the
optional ready queue shared by independent tiles and images.

On Windows, HIP batch mode reserves a fixed 8192 MiB workspace before starting
workers. The reservation must fit in half the available device memory. Set
`GP_HIP_WORKSPACE_MIB` to a smaller integer (minimum 128) for smaller workloads
or devices. If the workspace fills up, the batch fails without growing the
pool during encoding. Single-image mode does not use this reservation.

GPU timeouts have occurred on the R9700 under WDDM, including in a build
with device tracing and a fixed workspace. The cause is still under investigation.

## Windows ROCm 7.2.1

In a VS x64 developer PowerShell, set `ROCM_PATH` to the **expanded development
SDK** and `AV1GPU_IMAGE_DEPS` to the prefix containing the JPEG, PNG, zlib and
WebP development libraries. The commands below use the TheRock SDK directory layout.

```powershell
$rocm = $env:ROCM_PATH.Replace('\', '/')
$env:HIP_PLATFORM = 'amd'
$env:HIP_PATH = $rocm
$env:HIP_DEVICE_LIB_PATH = "$rocm/lib/llvm/amdgcn/bitcode"
$env:Path = "$rocm/bin;$rocm/lib/llvm/bin;$env:AV1GPU_IMAGE_DEPS/bin;$env:Path"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DAV1GPU_BACKEND=HIP `
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_PLATFORM=amd `
  -DCMAKE_C_COMPILER=amdclang -DCMAKE_CXX_COMPILER=amdclang++ `
  "-DCMAKE_HIP_COMPILER=$rocm/lib/llvm/bin/amdclang++.exe" `
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm" `
  "-DCMAKE_HIP_FLAGS=--rocm-path=$rocm --rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH" `
  "-DCMAKE_PREFIX_PATH=$env:AV1GPU_IMAGE_DEPS;$rocm"
cmake --build build-hip --target av1gpu
```

The initial HIP kernels and rocJPEG integration were adapted from two commits by solomoncyj.
[69a6d7c](https://github.com/solomoncyj/av1gpu/commit/69a6d7c) ·
[2a7bc07](https://github.com/solomoncyj/av1gpu/commit/2a7bc07)
