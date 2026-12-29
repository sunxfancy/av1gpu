# av1gpu：CUDA 与 ROCm/HIP 静态图像编码器

[English](README.md)

av1gpu 将 JPEG、PNG 和 WebP 静态图像编码为 AVIF。构建时选择 NVIDIA CUDA 或 AMD ROCm/HIP，两种后端使用同一个 `av1gpu` 命令行接口。

| 后端 | CMake 配置 | 本分支验证范围 |
|---|---|---|
| NVIDIA CUDA | `-DAV1GPU_BACKEND=CUDA`（默认） | 使用 nvcc 12.8 针对 `sm_89` 编译，已验证命令行程序启动。 |
| AMD ROCm/HIP | `-DAV1GPU_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx1201` | Windows、ROCm 7.2.1、Radeon AI PRO R9700。四张样图分别由 dav1d 和 libaom 解码，像素与编码器内部重建逐字节一致。 |

## 构建与使用

AMD 用户可以从源码构建 HIP 版本。R9700 的架构参数是 `gfx1201`，其他显卡请使用对应的架构。依赖、双后端构建命令和 Windows PowerShell 示例见[中文构建指南](docs/GPU_BACKENDS.zh-CN.md)。

```sh
av1gpu photo.jpg photo.avif
av1gpu --batch images --outdir encoded
av1gpu --help
```

默认质量为 60。编码器支持 8 位和 10 位输出、4:2:0 和 4:4:4 色度采样，以及透明通道。PNG 或 WebP 可以用 `--lossless` 进行无损编码。

## R9700 实测

Windows HIP 默认在显卡上执行模式搜索、分块、重建和滤波，CPU 完成熵编码。在 R9700 和 ROCm 7.2.1 上显式使用 `--gpu-entropy` 可能在 WDDM 下偶发停顿。CUDA 和 Linux HIP 默认使用 GPU 熵编码。

以默认质量批量编码四张样图，共 3.58 MP。三轮端到端耗时的中位数为 **1.09 秒**，各 AVIF 文件比对应的 JPEG 或 PNG 输入小 **53%–82%**。

## 上游 CUDA 测试

上游在 NVIDIA L4 等显卡上测量了吞吐量、文件大小和画质。详细数据、与 libaom 和 SVT-AV1 的对比，以及可复现的测试方法见[上游基准报告（英文）](docs/RESULTS.md)。完整的上游使用说明和示例保留在[英文 README](README.md)。

## 许可证

[BSD 2-Clause](LICENSE)
