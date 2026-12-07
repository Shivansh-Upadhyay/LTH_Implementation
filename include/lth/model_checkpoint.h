
#pragma once

#include <stdexcept>

#include "lth/initialization_snapshot.h"

namespace lth {

class ModelCheckpoint {
public:
    ModelCheckpoint(
        Network& network,
        int iteration,
        float validation_loss
    )
        : snapshot_(ParameterView(network)),
          iteration_(iteration),
          validation_loss_(validation_loss)
    {
        if (iteration < 0 || validation_loss < 0.0f) {
            throw std::invalid_argument(
                "Invalid model checkpoint metadata"
            );
        }
    }

    void restore(Network& network) const {
        ParameterView view(network);
        snapshot_.restore(view);
    }

    int iteration() const noexcept {
        return iteration_;
    }

    float validation_loss() const noexcept {
        return validation_loss_;
    }

private:
    InitializationSnapshot snapshot_;
    int iteration_;
    float validation_loss_;
};

}
