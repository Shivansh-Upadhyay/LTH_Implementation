
#pragma once

#include "lth/dataset_split.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace lth {

struct MiniBatch {
    Matrix images;
    Matrix labels;
};

inline std::vector<std::size_t> make_shuffled_indices(
    std::size_t sample_count,
    std::mt19937& generator
) {
    std::vector<std::size_t> indices(sample_count);

    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), generator);

    return indices;
}

inline MiniBatch make_mini_batch(
    const Matrix& images,
    const Matrix& labels,
    const std::vector<std::size_t>& indices,
    std::size_t start,
    std::size_t batch_size
) {
    if (images.rows != labels.rows) {
        throw std::invalid_argument(
            "Image and label counts do not match"
        );
    }

    if (indices.size() != static_cast<std::size_t>(images.rows)) {
        throw std::invalid_argument(
            "Index count does not match dataset size"
        );
    }

    if (batch_size == 0 || start >= indices.size()) {
        throw std::invalid_argument(
            "Invalid mini-batch range"
        );
    }

    const std::size_t count = std::min(
        batch_size,
        indices.size() - start
    );

    return MiniBatch{
        select_rows(images, indices, start, count),
        select_rows(labels, indices, start, count)
    };
}

}
