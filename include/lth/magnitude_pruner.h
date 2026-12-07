#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "mask.h"

namespace lth {

class MagnitudePruner {
public:
    static std::size_t prune(
        float* parameters,
        std::size_t parameter_count,
        BinaryMask& mask,
        double prune_fraction
    ) {
        if (parameter_count != mask.size()) {
            throw std::runtime_error(
                "MagnitudePruner: parameter count mismatch"
            );
        }

        if (parameter_count > 0 && parameters == nullptr) {
            throw std::invalid_argument(
                "MagnitudePruner: null parameter pointer"
            );
        }

        if (!std::isfinite(prune_fraction) ||
            prune_fraction < 0.0 ||
            prune_fraction > 1.0) {
            throw std::invalid_argument(
                "MagnitudePruner: prune fraction must be between 0 and 1"
            );
        }

        struct Candidate {
            std::size_t index;
            float magnitude;
        };

        std::vector<Candidate> candidates;
        candidates.reserve(mask.active_count());

        for (std::size_t i = 0; i < parameter_count; ++i) {
            if (mask.active(i)) {
                candidates.push_back({
                    i,
                    std::abs(parameters[i])
                });
            }
        }

        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const Candidate& a, const Candidate& b) {
                if (a.magnitude != b.magnitude) {
                    return a.magnitude < b.magnitude;
                }
                return a.index < b.index;
            }
        );

        const std::size_t prune_count =
            static_cast<std::size_t>(
                std::floor(prune_fraction * candidates.size())
            );

        for (std::size_t i = 0; i < prune_count; ++i) {
            const std::size_t index = candidates[i].index;
            mask.deactivate(index);
            parameters[index] = 0.0f;
        }

        mask.apply(parameters, parameter_count);

        return prune_count;
    }
};

}