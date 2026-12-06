# Litecore

Litecore is a small, CPU-only C++20 neural network core. It keeps the initial surface deliberately narrow: contiguous `float` tensors, basic broadcasting, 2D matrix multiplication, reverse-mode gradients, one dense layer, mean squared error, and SGD. It has no runtime dependencies and no wrapper around another tensor library.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/litecore_linear
```

CMake 3.20+ and a C++20 compiler are required. The library is header-only and can also be consumed with `add_subdirectory()` or by adding `include/` to the include path.

## Minimal use

```cpp
#include <litecore/litecore.hpp>
using namespace litecore;

Tensor x({2, 2}, {1, 0, 0, 1});
Linear layer(2, 1, 123);
SGD optimizer(0.01f);
Tensor loss = mse(layer.forward(x), Tensor({2, 1}, {1, 0}));
loss.backward();
optimizer.step(layer);
```

`Tensor::backward()` currently accepts scalar outputs. Call `zero_grad()` on trainable tensors before the next training step when you want fresh gradients. Matrix multiplication is a portable baseline implementation; no SIMD, OpenMP, CUDA, quantization, or memory pool is included.

## Scope

This is an intentionally compact starting framework, not a drop-in replacement for PyTorch or a performance claim. Supported dtypes are float32 only; tensors are contiguous; indexing and slicing, serialization, automatic mixed precision, convolution, normalization, dropout, and advanced optimizers are outside the initial scope.
