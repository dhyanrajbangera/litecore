# Roadmap and support status

| Area | Status |
|---|---|
| C++20 CPU build and CI | Implemented; tested with CMake/Ninja |
| Float32 tensor and gradient allocations | Integrated pooled allocator; reuse/allocation diagnostics; explicit trim |
| BasicTensor double and signed integer | Storage, indexing and full sum; no autodiff or elementwise API |
| Autodiff, broadcasting, matrix multiplication, reductions | Float32 operations; scalar backward; axis sum/mean |
| Modules | Linear parameter enumeration; Sequential references modules and aggregates parameters |
| Optimizers | SGD, momentum SGD, Adam, weight decay; per-parameter optimizer state |
| CUDA | Add and 2D matmul compiled/run on RTX 5050; direct smoke tests pass |
| Quantization | INT8 quantize/dequantize and quantized 2D matmul |
| CPU parallelism | Optional OpenMP matmul row parallelism |
| Benchmarks | Litecore timing plus optional Eigen comparison target; PyTorch timing script; neither external package is required |
| Remaining | Tensor views, richer dtype operations/autodiff, automatic CUDA dispatch, CUDA CMake/MSVC detection polish, comprehensive independent framework performance studies |

Benchmarks produce measurements only when run locally. Do not claim a speedup without comparing the same shapes, dtype, threads, warmup and hardware.
