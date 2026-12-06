# Roadmap and support status

| Area | Status |
|---|---|
| CMake project, header-only CPU core | Implemented |
| Dynamic shapes, contiguous float32, broadcasting | Implemented |
| Reshape/transpose, elementwise math, reductions | Implemented (sum/mean across all elements) |
| Reverse-mode gradients | Implemented for listed tensor operations; scalar loss backward |
| Linear, ReLU/sigmoid/tanh, MSE, SGD | Implemented |
| Automated checks and example | Implemented |
| Float64/integer dtypes, views/slices, arbitrary-axis reductions | Future work |
| Sequential/module/parameter registry, CE, LayerNorm, dropout | Future work |
| Momentum/Adam/weight decay | Future work |
| Arena/pool and allocation diagnostics | Future work |
| SIMD/OpenMP optimized CPU kernels | Future work |
| CUDA | Future work; CPU remains the only backend |
| INT8 inference quantization | Future work |
| External benchmark comparisons | Not performed; bundled timer is a local smoke benchmark only |

Implement each future backend behind a stable operation interface, with CPU parity tests before performance work. Do not advertise a feature until its tests and build path exist.
