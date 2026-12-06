# Litecore

Litecore is a small, CPU-only C++20 neural network core. Its initial surface is deliberately narrow: contiguous `float` tensors, broadcasting, 2D matrix multiplication, reverse-mode gradients, a dense layer, ReLU/sigmoid/tanh, mean squared error, and SGD. It has no runtime dependencies and no wrapper around another tensor library.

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

`Tensor::backward()` currently accepts scalar outputs. Matrix multiplication is a portable baseline implementation. CUDA, quantization, advanced optimizers, and memory pooling are not implemented in this release.

## Scope

This is an intentionally compact framework, not a drop-in replacement for PyTorch or a performance claim. Supported dtype is float32; tensors are contiguous. Indexing and slicing, serialization, automatic mixed precision, convolution, normalization, dropout, and GPU execution remain future work.
