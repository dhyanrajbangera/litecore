# Phase status

| Phase | Status |
|---|---|
| CMake structure, CPU build, CI | Implemented and CPU tested |
| Float32 Tensor | Broadcasting, views-by-copy reshape/transpose/slice, indexing, elementwise ops, 2D matmul, reductions, scalar reverse autodiff |
| Typed CPU tensors | float64/int32/int64 storage, same-shape arithmetic, reshape, transpose, matmul, full/axis sum and mean; float64 gradients for supported ops; no integer gradients |
| Neural API | Linear/Sequential parameter registry, activations, losses, LayerNorm, Dropout |
| Optimizers | SGD, momentum SGD, Adam, weight decay and module stepping |
| Memory | Reused Tensor and gradient buffers with counters and trim |
| CPU backend | Portable matmul and optional OpenMP row parallelism |
| CUDA backend | Persistent device buffers, add and matmul dispatch; CUDA CMake build and RTX 5050 tests pass |
| CUDA autodiff | `DeviceAutogradTensor` supports add/matmul/sum scalar backward; gradients are computed on host and therefore require downloads |
| Quantization | INT8 quantize/dequantize and quantized matmul |
| Benchmarks | Same-input Litecore/NumPy CPU comparison run; optional Eigen target remains unrun because Eigen is not installed |

Benchmark run (Windows, 256x256, same deterministic float32 inputs, 5 warmups, 25-run median): Litecore 2.2683 ms; NumPy 2.5.5 0.1445 ms. This measures this portable Litecore kernel against NumPy's installed numerical backend and is hardware/thread configuration specific.
