
#pragma once

#include <nnlib/nnlib.h>

#include "lth/dataset_split.h"
#include "lth/experiment_config.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace lth {

struct MNISTDataset {
    DatasetSplit training_validation;

    Matrix test_images;
    Matrix test_labels;
};

inline MNISTDataset load_mnist_dataset(
    const std::string& data_directory,
    const ExperimentConfig& config
) {
    const std::string train_images_path =
        data_directory + "/train-images-idx3-ubyte";

    const std::string train_labels_path =
        data_directory + "/train-labels-idx1-ubyte";

    const std::string test_images_path =
        data_directory + "/t10k-images-idx3-ubyte";

    const std::string test_labels_path =
        data_directory + "/t10k-labels-idx1-ubyte";

    const int training_validation_count =
        static_cast<int>(
            config.training_size + config.validation_size
        );

    const int test_count =
        static_cast<int>(config.test_size);

    Matrix all_train_images =
        load_images(train_images_path, training_validation_count);

    Matrix all_train_labels =
        load_labels(train_labels_path, training_validation_count);

    Matrix test_images =
        load_images(test_images_path, test_count);

    Matrix test_labels =
        load_labels(test_labels_path, test_count);

    if (all_train_images.rows != training_validation_count ||
        all_train_labels.rows != training_validation_count) {
        throw std::runtime_error(
            "Unexpected MNIST training dataset size"
        );
    }

    if (test_images.rows != test_count ||
        test_labels.rows != test_count) {
        throw std::runtime_error(
            "Unexpected MNIST test dataset size"
        );
    }

    if (all_train_images.cols != config.input_size ||
        test_images.cols != config.input_size ||
        all_train_labels.cols != config.output_size ||
        test_labels.cols != config.output_size) {
        throw std::runtime_error(
            "Unexpected MNIST data dimensions"
        );
    }

    DatasetSplit split = split_dataset(
        all_train_images,
        all_train_labels,
        config.training_size,
        config.validation_size,
        config.seed
    );

    return MNISTDataset{
        std::move(split),
        std::move(test_images),
        std::move(test_labels)
    };
}

}
