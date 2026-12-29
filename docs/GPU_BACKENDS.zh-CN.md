# GPU 后端构建指南

[English](GPU_BACKENDS.md)

默认后端是 CUDA。使用 `-DAV1GPU_BACKEND=CPU` 可单独构建 CPU 库与测试。原有 `-DAV1GPU_CUDA=OFF` 仍可使用。
AMD 显卡使用独立构建目录并选择 HIP，两种后端都生成同名的 `av1gpu` 命令行程序。

```sh
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-cuda --target av1gpu
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DAV1GPU_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip --target av1gpu
```

请按实际显卡指定架构，R9700 使用 `gfx1201`。HIP 构建依赖 ROCm、hipCUB、rocPRIM
以及 JPEG、PNG、zlib 和 WebP 开发库，rocJPEG 可选。Windows 请在 Visual Studio x64
开发环境中用 Ninja 和 AMD Clang 编译全部三种语言。对于非标准目录的 SDK，设置
`HIP_PLATFORM=amd`，将 `ROCM_PATH` 和 `HIP_PATH` 指向 SDK 根目录，并让程序能找到
运行时及图像库 DLL。HIP 默认按对角线的依赖顺序处理重建任务。Windows 使用一个编码器，读取和编码的目标批量分别为 4 MP、8 MP。即使调整批量目标，默认调度器每次也最多提交 64 个超级块。设置
`GP_RC_PERSISTENT=1` 可测试跨图像和 tile 共享的就绪队列。每次内核调度最多处理
同一色度格式的 128 个超级块；Windows HIP 原有的批量限制也适用于此调度器。

Windows HIP 默认在 AMD 显卡上执行模式分析、分块决策、重建和滤波，最后由 CPU
完成熵编码。R9700 配合 ROCm 7.2.1 时，显式启用 `--gpu-entropy` 可能在 WDDM
下偶发停顿。Linux HIP 和 CUDA 继续默认使用 GPU 熵编码。

## Windows ROCm 7.2.1

在 VS x64 开发者 PowerShell 中，将 `ROCM_PATH` 设为展开后的开发 SDK，
将 `AV1GPU_IMAGE_DEPS` 设为四个图像开发库的安装前缀。以下命令使用 TheRock SDK 的目录结构。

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

HIP 内核和 rocJPEG 接口移植自 solomoncyj 的两次 ROCm 提交。
[69a6d7c](https://github.com/solomoncyj/av1gpu/commit/69a6d7c) ·
[2a7bc07](https://github.com/solomoncyj/av1gpu/commit/2a7bc07)
