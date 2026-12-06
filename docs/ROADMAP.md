# Phase status

| Phase | Status |
|---|---|
| Structure/build | CMake CPU and optional CUDA configurations build |
| Tensor | Float32 Tensor plus BasicTensor<float64/int32/int64>; typed tensors support same-shape add/subtract/multiply, sum, indexing; float64 reverse autodiff for these paths |
| Memory | Tensor/gradient buffers use pooled allocator with allocation/reuse counters and trim |
| Autograd | Float32 operations and scalar backward; typed autodiff currently float64 only |
| Neural API | Linear, Sequential, activations, MSE/CE, LayerNorm, Dropout, parameters |
| Optimizers | SGD, MomentumSGD, Adam, weight decay, per-parameter state |
| CPU backend | Portable baseline and optional OpenMP matmul loop |
| CUDA | CMake-enabled backend with device-aware DeviceTensor add/matmul dispatch, compiled and tested on RTX 5050 |
| Quantization | INT8 quantize/dequantize and quantized matmul |
| Benchmarks | Litecore benchmark; optional Eigen comparison; PyTorch script. Eigen/PyTorch comparisons were skipped because not installed in this environment |

The CUDA backend copies host vectors to device for each operation and returns results to host; persistent device-resident storage and autodiff on CUDA are future work. The framework is experimental and measurements are not performance claims.

## Verification update

- Persistent CUDA buffers now stay device-side through add/matmul; the host copy is lazy and occurs when `values()` is requested.
- Verified CMake CUDA build and CTest on RTX 5050 with CUDA 13.5.
- CPU 256x256 matmul comparison on identical deterministic inputs (25-run median after warmup): Litecore 2.2683 ms; NumPy 2.5.5 0.1445 ms. This compares the current simple CPU kernel with NumPy's configured backend on this machine; thread/backend settings can affect results.
- Eigen was not installed, so the optional Eigen comparison did not run.
