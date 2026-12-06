# Litecore

Litecore is a compact, dependency-free C++20 CPU neural network framework. The core is header-only and stores contiguous float32 tensors. It includes shape-safe broadcasting, 2D matrix multiplication, reverse-mode autodiff, basic activations, a dense layer, MSE, and SGD.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/litecore_linear
```

Needs CMake 3.20+ and any C++20 compiler. No external runtime library is required. Set `-DLITECORE_BUILD_BENCHMARKS=ON` for a simple local matmul timing executable; timings are measurements from your machine and are not comparative claims.

## Optional CUDA backend

Install the NVIDIA CUDA Toolkit and configure with `-DLITECORE_ENABLE_CUDA=ON`. This builds `litecore_cuda` with standalone device-side vector addition and 2D matrix multiplication APIs from `<litecore/cuda.hpp>`. CUDA remains optional; the default CPU build does not look for or link CUDA. Run the CUDA smoke test with CTest on a CUDA-capable machine.

## API

```cpp
#include <litecore/litecore.hpp>
using namespace litecore;
Tensor x({2, 2}, {1, 0, 0, 1});
Tensor target({2, 1}, {1, 0});
Linear model(2, 1, 123);
SGD optimizer(0.01f);
Tensor loss = mse(model.forward(x), target);
loss.backward();
optimizer.step(model);
```

Available operations: add, subtract, multiply, divide (with broadcasting); reshape; transpose; sum; mean; ReLU; sigmoid; tanh; 2D matmul; scalar backward; zero_grad. Gradients accumulate between backward calls until zero_grad is called. The training example demonstrates a simple fit. `ctest` exercises broadcasting, gradients, transpose, invalid shapes, and training convergence.

## Design and current limits

The project favors a small, readable baseline over claiming speed without comparisons. It currently supports float32 only, contiguous storage, and 2D matmul. There is no CUDA implementation, memory pool, quantization, SIMD/OpenMP kernel, serialization, slicing/indexing, cross entropy, normalization, dropout, Sequential container, momentum, or Adam yet. The test suite is deliberately dependency-free. See `docs/ROADMAP.md` for extension stages.
## Design and current limits

Float32 Tensor data and gradient buffers use a reusable pooled allocator; inspect `allocation_stats()` and call `trim_tensor_pool()` to release cached blocks. `BasicTensor<T>` supplies storage, indexing, and sum for double and signed integer types, without autograd. `Module` exposes trainable parameters; `Sequential` can register modules by reference; SGD, MomentumSGD, and Adam support weight decay and can step a module. Keep modules alive while a Sequential refers to them.

Enable `-DLITECORE_BUILD_BENCHMARKS=ON` for Litecore timing and an optional Eigen comparison (`find_package(Eigen3)`). `benchmarks/pytorch_compare.py` runs a PyTorch CPU timing when PyTorch is installed. These report local measurements, not precomputed performance claims.

CUDA kernels are a separate backend API rather than automatic Tensor device dispatch. `BasicTensor<T>` currently provides storage/indexing/sum, not autograd or broad elementwise operations. See `docs/ROADMAP.md` for the support boundary.

`BasicTensor<T>` supports float64 and signed integer storage with indexing, same-shape add/subtract/multiply, and sum. Float64 supports reverse gradients for these operations; integer tensors intentionally do not track gradients. `DeviceTensor` dispatches add and 2D matmul to CUDA when either input is marked CUDA, while CPU remains the default. The current CUDA wrapper copies data to/from device per operation; it does not keep persistent GPU allocations.

`DeviceTensor` now keeps a CUDA buffer across GPU operations and downloads lazily on `values()`. Benchmark script `benchmarks/numpy_compare.py` uses identical deterministic inputs to the C++ Litecore comparison; timings are local and depend on NumPy's BLAS/thread configuration.

Typed CPU tensors now include same-shape arithmetic, reshape, transpose, 2D matmul, and full/axis reductions; float64 autograd covers these operations. Integer tensors are intentionally non-differentiable. `DeviceAutogradTensor` supports CUDA/CPU add, matmul, and scalar sum backward; its gradient pass currently reads outputs to the host and runs there, while forward values remain device-dispatched.
