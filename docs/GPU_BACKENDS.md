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
JPEG, PNG, zlib and WebP development files. rocJPEG is optional. On Windows
use a Visual Studio x64 developer shell, Ninja and AMD Clang for C, C++ and HIP.
For a relocated SDK, set `HIP_PLATFORM=amd`, point `ROCM_PATH` and `HIP_PATH`
at its root, and put its runtime DLLs and the image DLLs on the executable search path.
The default HIP reconstruction scheduler processes diagonals in dependency order.
On Windows, one encoder groups images with an 8 MP encode target and a 4 MP ingest
target. Each reconstruction dispatch handles at most 64 superblocks, including
when a batch target is overridden.
Set `GP_RC_PERSISTENT=1` to test the ready queue shared by independent tiles and images.
Each dispatch claims up to 128 superblocks of one chroma layout. The Windows HIP
batch limits also apply to this scheduler.

On Windows HIP, the default uses AMD GPU analysis, partition decisions,
reconstruction and filtering, followed by CPU entropy coding. The optional
`--gpu-entropy` path can stall intermittently under WDDM on the R9700
with ROCm 7.2.1. Linux HIP and CUDA keep their GPU entropy defaults.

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

The HIP kernels and rocJPEG integration were adapted from two commits by solomoncyj.
[69a6d7c](https://github.com/solomoncyj/av1gpu/commit/69a6d7c) ·
[2a7bc07](https://github.com/solomoncyj/av1gpu/commit/2a7bc07)
