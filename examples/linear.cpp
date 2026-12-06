#include <litecore/litecore.hpp>
#include <iostream>

int main() {
    using namespace litecore;
    Tensor x({4, 2}, {0, 0, 0, 1, 1, 0, 1, 1});
    Tensor y({4, 1}, {0, 0, 0, 1});
    Linear layer(2, 1, 7);
    SGD optimizer(0.05f);

    for (int step = 0; step < 300; ++step) {
        auto prediction = layer.forward(x);
        auto loss = mse(prediction, y);
        loss.backward();
        optimizer.step(layer);
        layer.weight().zero_grad();
        layer.bias().zero_grad();
    }
    std::cout << "Final loss: " << mse(layer.forward(x), y).values()[0] << '\n';
}
