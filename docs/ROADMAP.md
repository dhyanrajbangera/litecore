# Roadmap and support status

| Area | Status |
|---|---|
| CPU C++20 build, tensors, autodiff and neural API | Implemented; float32 autograd core with tests |
| Additional dtype containers | Float64 and signed integer storage/reduction/index support via `BasicTensor<T>`; autodiff remains float32 |
| Reductions | Sum/mean over all elements and sum/mean along a selected axis with gradients |
| Model/parameter registry | `Module` interface, Linear parameter enumeration, Sequential module composition |
| Optimizers | SGD, momentum SGD, Adam; weight decay remains future work |
| Buffer reuse | Standalone byte pool and counters; Tensor allocator is not pool-backed |
| Quantization | INT8 quantize/dequantize and quantized 2D matrix multiplication |
| CUDA | Vector add and 2D matmul compiled with CUDA 13.5 and executed on RTX 5050; smoke test passes |
| CUDA CMake target | CMake compiler detection remains environment-sensitive; direct NVCC build/test is verified |
| CPU optimization | Optional OpenMP-enabled matmul row loop; SIMD specialization not included |
| Benchmarks | Local matmul smoke timer; no external framework comparison |

CUDA Windows build command needs a Visual Studio Developer Command Prompt with the CUDA Toolkit selected. The standard CMake CPU-only build stays independent of CUDA.
