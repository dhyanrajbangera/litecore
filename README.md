# Litecore

Litecore is a compact C++20 tensor and neural network framework. Its core is a header-first library with a portable CPU path, reverse-mode autodiff, trainable modules, optimizers, and an optional CUDA backend.

[Project website](https://dhyanrajbangera.github.io/litecore/) · [Roadmap](docs/ROADMAP.md) · [MIT License](LICENSE)

## Get started

Requirements: CMake 3.20+ and a C++20 compiler.

    git clone https://github.com/dhyanrajbangera/litecore.git
    cd litecore
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure

The litecore_linear example trains a small model. Litecore has no required runtime dependencies.

## Example

    #include <litecore/litecore.hpp>
    using namespace litecore;

    Tensor x({2, 2}, {1, 0, 0, 1});
    Tensor target({2, 1}, {1, 0});
    Linear model(2, 1, 123);
    SGD optimizer(0.01f);

    Tensor loss = mse(model.forward(x), target);
    loss.backward();
    optimizer.step(model);
    model.weight().zero_grad();
    model.bias().zero_grad();

## Capabilities

- Float32 tensors with broadcasting, slicing, indexing, elementwise math, 2D matrix multiplication, and reductions.
- Reverse-mode autodiff for supported operations.
- Typed CPU tensors for float64, int32, and int64, with typed arithmetic and reductions; float64 supports gradients for its implemented operations.
- Neural modules, parameter registration, common activations and losses, and SGD, MomentumSGD, and Adam optimizers.
- Reusable CPU tensor and gradient buffers with allocation diagnostics.
- Optional OpenMP CPU loops and an opt-in CUDA backend for supported operations.
- INT8 quantization utilities and local benchmark programs.

See [docs/ROADMAP.md](docs/ROADMAP.md) for specific support boundaries. CUDA is optional and must be enabled at configure time with -DLITECORE_ENABLE_CUDA=ON; it is not required for CPU builds.

## Website

The responsive project site and [developer guide](https://dhyanrajbangera.github.io/litecore/docs.html) live in [site/](site/). They use plain HTML, CSS, and JavaScript and need no build step. Hosting instructions are in [site/README.md](site/README.md).

## License

Litecore is released under the MIT License. See [LICENSE](LICENSE).
