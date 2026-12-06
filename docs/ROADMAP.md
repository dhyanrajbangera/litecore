# Roadmap and support status

| Area | Status |
|---|---|
| CMake header-only CPU library | Implemented and CI configured |
| Float32 tensors, broadcasting, elementwise ops, reshape/transpose/slice/index | Implemented |
| Sum/mean all and selected axis; scalar reverse autodiff | Implemented |
| Dense module with parameter enumeration; simple Sequential | Implemented |
| ReLU/sigmoid/tanh/softmax, MSE/cross entropy, layer norm, dropout | Implemented |
| SGD, momentum SGD, Adam | Implemented |
| Reusable byte buffer pool with allocation/cache counters | Implemented as standalone utility (not wired into tensor allocator) |
| INT8 inference quantize/dequantize | Implemented; quantized matmul not yet included |
| Float64 and integer tensor storage/autodiff | Not implemented |
| Weight decay, module registration inside Sequential | Not implemented |
| Pool integrated with tensor lifetime / allocator | Not implemented |
| SIMD/OpenMP CPU kernels | Not implemented |
| CUDA elementwise add and 2D matmul kernels | Compiled with CUDA 13.5 and run on RTX 5050; direct smoke test passes |
| CMake CUDA enable path | Still unverified: CMake compiler detection on this mixed Zig/MSVC Windows toolchain fails |
| External benchmark comparisons | Not performed |

CUDA verification requires installing a compatible NVIDIA CUDA Toolkit and compiling the optional `.cu` backend on this device. Current verified build uses Zig Clang + CMake/Ninja on CPU.
