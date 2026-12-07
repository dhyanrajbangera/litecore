# Contributing to Litecore

Thanks for taking the time to improve Litecore. Bug reports, documentation fixes, examples, and focused code changes are welcome.

## Before changing code

- Search existing issues and pull requests for related work.
- For a larger change, open an issue first so the design and scope can be discussed.
- Keep changes focused and document new public APIs and their supported shapes, types, and device paths.
- Do not describe an operation as supported until the implementation and its limits are clear.

## Build and check

The standard build uses CMake 3.20+ and a C++20 compiler:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Add or update focused tests for behavior changes. Keep the default CPU build independent of optional CUDA and OpenMP toolchains. If a change affects an optional backend, describe the configuration and hardware used to validate it in the pull request.

## Pull requests

Include the motivation, behavior change, public API or compatibility impact, and validation performed. Update the README, developer guide, or roadmap when support boundaries change. Keep benchmark claims tied to the exact machine, compiler, inputs, and comparison setup. Ensure the CI workflow passes before requesting review.

By participating, you agree to follow the project [Code of Conduct](CODE_OF_CONDUCT.md).
