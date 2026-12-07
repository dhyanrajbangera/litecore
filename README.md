# Litecore

[![CI](https://github.com/dhyanrajbangera/litecore/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dhyanrajbangera/litecore/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Litecore is a compact, header-first C++20 library for tensor operations and small neural networks. It provides a portable CPU core, reverse-mode differentiation for supported operations, trainable modules, and an optional CUDA API.

[Website](https://dhyanrajbangera.github.io/litecore/) · [Developer guide](https://dhyanrajbangera.github.io/litecore/docs.html) · [Motion Lab](https://dhyanrajbangera.github.io/litecore/motion.html) · [Focus deck](https://dhyanrajbangera.github.io/litecore/motion-deck.html) · [Roadmap and support limits](docs/ROADMAP.md)

## Build

Requirements: CMake 3.20 or newer and a C++20 compiler. The standard CPU build has no required third-party dependencies.

```sh
git clone https://github.com/dhyanrajbangera/litecore.git
cd litecore
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The build produces `litecore_linear`, a small training example. With a single-configuration generator it is at `build/litecore_linear` (or `build/litecore_linear.exe` on Windows); Visual Studio places it under `build/Release/`.

## Use Litecore

Link the `litecore` CMake interface target and include the public header:

```cpp
#include <litecore/litecore.hpp>

using namespace litecore;

Tensor inputs({2, 2}, {1, 0, 0, 1});
Tensor targets({2, 1}, {1, 0});
Linear model(2, 1, 123);
SGD optimizer(0.01f);

Tensor loss = mse(model.forward(inputs), targets);
loss.backward();
optimizer.step(model);
model.weight().zero_grad();
model.bias().zero_grad();
```

For a complete buildable example, see [`examples/linear.cpp`](examples/linear.cpp).

## What is included

- Float32 `Tensor`: elementwise arithmetic, broadcasting, indexing, reshape, transpose, slicing, 2D matrix multiplication, reductions, and reverse-mode autodiff for supported operations.
- `BasicTensor<T>`: typed CPU storage and operations for float64, int32, and int64. Float64 gradients cover supported operations; integer tensors are non-differentiable.
- Modules and training: `Linear`, `Sequential`, parameter registration, common activations and losses, `LayerNorm`, `Dropout`, SGD, MomentumSGD, and Adam.
- CPU utilities: reusable tensor and gradient buffers, allocation counters, optional OpenMP loops, and INT8 quantization helpers.
- Optional CUDA API: device addition and 2D matrix multiplication. CUDA autodiff supports add, matmul, and sum, with gradient calculations that read values on the host.

See the [support matrix and roadmap](docs/ROADMAP.md) for exact operation coverage and current limits. CUDA uses a separate device API; it is not automatic dispatch from the default `Tensor` API.

## CMake options

| Option | Default | Purpose |
| --- | --- | --- |
| `LITECORE_BUILD_EXAMPLES` | `ON` | Build the linear model example. |
| `LITECORE_BUILD_TESTS` | `ON` | Build and register CPU tests with CTest. |
| `LITECORE_BUILD_BENCHMARKS` | `OFF` | Build local CPU benchmark programs. |
| `LITECORE_ENABLE_OPENMP` | `OFF` | Require and enable OpenMP CPU loops. |
| `LITECORE_ENABLE_CUDA` | `OFF` | Enable the optional CUDA backend; requires a CUDA toolkit and compiler. |

For example, configure an OpenMP build with `-DLITECORE_ENABLE_OPENMP=ON`. CUDA builds use `-DLITECORE_ENABLE_CUDA=ON` and require a CUDA-capable toolchain. Keep optional backends disabled for a dependency-free CPU build.

## Project resources

- [Developer guide](site/docs.html), [Motion Lab](site/motion.html), [Focus deck](site/motion-deck.html), and [project website](site/)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [License](LICENSE)

Litecore is an actively developed project. Review the roadmap before depending on a particular operation or backend. Benchmark results are machine- and workload-specific and are not general performance guarantees.
