#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include <nnlib/nnlib.h>

#include "mask.h"

namespace lth {

inline void apply_weight_masks(
    Network& network,
    const std::vector<BinaryMask>& masks
) {
    if (network.layers.size() != masks.size()) {
        throw std::runtime_error(
            "MaskedTraining: layer and mask count mismatch"
        );
    }

    for (std::size_t i = 0; i < network.layers.size(); ++i) {
        auto& weights = network.layers[i].W;

        if (weights.data.size() != masks[i].size()) {
            throw std::runtime_error(
                "MaskedTraining: weight and mask size mismatch"
            );
        }

        masks[i].apply(
            weights.data.data(),
            weights.data.size()
        );
    }
}

inline void apply_weight_gradient_masks(
    Network& network,
    const std::vector<BinaryMask>& masks
) {
    if (network.layers.size() != masks.size()) {
        throw std::runtime_error(
            "MaskedTraining: layer and mask count mismatch"
        );
    }

    for (std::size_t i = 0; i < network.layers.size(); ++i) {
        auto& gradients = network.layers[i].dW;

        if (gradients.data.size() != masks[i].size()) {
            throw std::runtime_error(
                "MaskedTraining: gradient and mask size mismatch"
            );
        }

        masks[i].apply(
            gradients.data.data(),
            gradients.data.size()
        );
    }
}

inline void masked_optimizer_step(
    Network& network,
    Optimizer& optimizer,
    const std::vector<BinaryMask>& masks
) {
    // Prevent masked weights from participating in the update.
    apply_weight_masks(network, masks);

    // Prevent gradients from updating masked weights.
    apply_weight_gradient_masks(network, masks);

    // Perform the optimizer update.
    network.step(optimizer);

    // Project masked weights back to exactly zero.
    apply_weight_masks(network, masks);
}

}