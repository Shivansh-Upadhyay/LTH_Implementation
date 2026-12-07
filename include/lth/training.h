
#pragma once

#include <nnlib/nnlib.h>

#include "lth/masked_training.h"

#include <stdexcept>
#include <vector>

namespace lth {

// Train one ordinary, unpruned mini-batch.
inline float train_batch(
    Network& network,
    Optimizer& optimizer,
    Matrix& images,
    Matrix& labels
) {
    if (images.rows != labels.rows || images.rows == 0) {
        throw std::invalid_argument(
            "Invalid training batch dimensions"
        );
    }

    Matrix scores = network.forward(images);
    float loss = cross_entropy_loss(scores, labels);
    Matrix gradient = cross_entropy_grad(scores, labels);

    network.backward(gradient);
    network.step(optimizer);

    return loss;
}

// Train one mini-batch while enforcing pruning masks.
inline float train_batch_masked(
    Network& network,
    Optimizer& optimizer,
    Matrix& images,
    Matrix& labels,
    const std::vector<BinaryMask>& masks
) {
    if (images.rows != labels.rows || images.rows == 0) {
        throw std::invalid_argument(
            "Invalid training batch dimensions"
        );
    }

    // Ensure pruned weights are zero before the forward pass.
    apply_weight_masks(network, masks);

    Matrix scores = network.forward(images);
    float loss = cross_entropy_loss(scores, labels);
    Matrix gradient = cross_entropy_grad(scores, labels);

    network.backward(gradient);

    // Mask gradients, update parameters, and reapply masks.
    masked_optimizer_step(network, optimizer, masks);

    return loss;
}

}
