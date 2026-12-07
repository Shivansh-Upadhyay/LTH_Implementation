
#pragma once

#include <nnlib/nnlib.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace lth {

struct DatasetSplit {
    Matrix train_images;
    Matrix train_labels;
    Matrix validation_images;
    Matrix validation_labels;
};

inline Matrix select_rows(
    const Matrix& source,
    const std::vector<std::size_t>& indices,
    std::size_t start,
    std::size_t count
) {
    Matrix result(
        static_cast<int>(count),
        source.cols
    );

    for (std::size_t i = 0; i < count; ++i) {
        std::size_t source_row = indices[start + i];

        for (int j = 0; j < source.cols; ++j) {
            result.data[i * source.cols + j] =
                source.data[source_row * source.cols + j];
        }
    }

    return result;
}

inline DatasetSplit split_dataset(
    const Matrix& images,
    const Matrix& labels,
    std::size_t training_size,
    std::size_t validation_size,
    std::uint32_t seed
) {
    if (images.rows != labels.rows) {
        throw std::invalid_argument(
            "Image and label counts do not match"
        );
    }

    if (training_size + validation_size >
        static_cast<std::size_t>(images.rows)) {
        throw std::invalid_argument(
            "Requested split exceeds dataset size"
        );
    }

    std::vector<std::size_t> indices(images.rows);
    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 generator(seed);
    std::shuffle(indices.begin(), indices.end(), generator);

    DatasetSplit result{
        select_rows(images, indices, 0, training_size),
        select_rows(labels, indices, 0, training_size),
        select_rows(
            images, indices, training_size, validation_size
        ),
        select_rows(
            labels, indices, training_size, validation_size
        )
    };

    return result;
}

}
