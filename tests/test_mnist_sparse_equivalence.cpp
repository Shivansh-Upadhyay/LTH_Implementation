#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <nnlib/nnlib.h>

#include "lth/experiment_config.h"
#include "lth/mask_io.h"
#include "lth/mnist_dataset.h"
#include "lth/sparse_conversion.h"

int main() {
    using namespace lth;

    ExperimentConfig config;

    Network network(config.seed);
    network.add(784, 300, Act::ReLU, Init::GlorotNormal);
    network.add(300, 100, Act::ReLU, Init::GlorotNormal);
    network.add(100, 10, Act::None, Init::GlorotNormal);

    network.load("results/imp_full/round_07/best_model.bin");

    const std::vector<std::size_t> layer_sizes = {
        784 * 300,
        300 * 100,
        100 * 10
    };

    IMPRoundResult round{};
    round.round = 7;
    round.masks_per_layer = load_masks_csv(
        "results/imp_full/round_07/masks.csv",
        layer_sizes);

    SparseNetwork sparse = make_sparse_network(network, round);

    Network dense_reference = network;

    for (std::size_t layer = 0;
         layer < dense_reference.layers.size(); ++layer) {
        const auto& mask = round.masks_per_layer[layer];

        for (std::size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] == 0) {
                dense_reference.layers[layer].W.data[i] = 0.0f;
            }
        }
    }

    // Load the same MNIST test set used by the IMP experiment.
    MNISTDataset dataset = load_mnist_dataset("../NNLib/data", config);

    const Matrix& test_images = dataset.test_images;

    if (test_images.rows != 10000 || test_images.cols != 784) {
        throw std::runtime_error("Unexpected MNIST test dimensions");
    }

    constexpr int batch_size = 100;
    constexpr float tolerance = 1e-4f;

    std::size_t matching_predictions = 0;
    std::size_t total_predictions = 0;
    float max_difference = 0.0f;

    for (int start = 0; start < test_images.rows; start += batch_size) {
        const int count =
            std::min(batch_size, test_images.rows - start);

        Matrix batch(count, test_images.cols);

        for (int r = 0; r < count; ++r) {
            for (int c = 0; c < test_images.cols; ++c) {
                batch.data[r * batch.cols + c] =
                    test_images.data[(start + r) * test_images.cols + c];
            }
        }

        Matrix dense_output = batch;
        for (Dense& layer : dense_reference.layers) {
            dense_output = layer.forward(dense_output);
        }

        Matrix sparse_output = sparse.forward(batch);

        for (std::size_t i = 0; i < dense_output.data.size(); ++i) {
            const float difference =
                std::fabs(dense_output.data[i] - sparse_output.data[i]);

            if (!std::isfinite(difference)) {
                throw std::runtime_error("Non-finite output encountered");
            }

            max_difference = std::max(max_difference, difference);

            if (difference > tolerance) {
                throw std::runtime_error(
                    "Dense and sparse outputs exceed tolerance");
            }
        }

        for (int r = 0; r < count; ++r) {
            int dense_prediction = 0;
            int sparse_prediction = 0;

            for (int c = 1; c < 10; ++c) {
                if (dense_output.at(r, c) >
                    dense_output.at(r, dense_prediction)) {
                    dense_prediction = c;
                }

                if (sparse_output.at(r, c) >
                    sparse_output.at(r, sparse_prediction)) {
                    sparse_prediction = c;
                }
            }

            if (dense_prediction == sparse_prediction) {
                ++matching_predictions;
            }

            ++total_predictions;
        }
    }

    const double agreement =
        100.0 * matching_predictions / total_predictions;

    std::cout << "MNIST test examples: " << total_predictions << '\n';
    std::cout << "Prediction agreement: " << agreement << "%\n";
    std::cout << "Maximum absolute output difference: "
              << max_difference << '\n';

    if (matching_predictions != total_predictions) {
        throw std::runtime_error(
            "Sparse and dense predictions are not identical");
    }

    std::cout << "MNIST sparse equivalence test passed.\n";
    return 0;
}
