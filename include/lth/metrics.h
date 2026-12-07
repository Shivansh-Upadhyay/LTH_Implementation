
#pragma once

#include <nnlib/nnlib.h>

#include <stdexcept>

namespace lth {

struct EvaluationMetrics {
    float loss;
    float accuracy;
};

inline EvaluationMetrics evaluate(
    Network& network,
    Matrix& images,
    Matrix& labels
) {
    if (images.rows == 0 || images.rows != labels.rows) {
        throw std::invalid_argument(
            "Invalid evaluation dataset dimensions"
        );
    }

    if (images.cols != network.layers.front().W.rows ||
        labels.cols != network.layers.back().W.cols) {
        throw std::invalid_argument(
            "Evaluation dataset dimensions do not match network"
        );
    }

    // Forward pass: obtain the network's predictions.
    Matrix scores = network.forward(images);

    // Calculate average cross-entropy loss.
    float loss = cross_entropy_loss(scores, labels);

    // Calculate classification accuracy.
    std::size_t correct = 0;

    for (int i = 0; i < scores.rows; ++i) {
        int predicted_class = 0;
        int actual_class = 0;

        for (int j = 1; j < scores.cols; ++j) {
            if (scores.at(i, j) > scores.at(i, predicted_class)) {
                predicted_class = j;
            }

            if (labels.at(i, j) > labels.at(i, actual_class)) {
                actual_class = j;
            }
        }

        if (predicted_class == actual_class) {
            ++correct;
        }
    }

    float accuracy =
        static_cast<float>(correct) / scores.rows;

    return {loss, accuracy};
}

}
