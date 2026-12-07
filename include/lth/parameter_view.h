
#pragma once

#include <cstddef>
#include <vector>

#include <nnlib/nnlib.h>

namespace lth {

enum class ParameterType {
    Weights,
    Biases
};

class ParameterGroupView {
public:
    ParameterGroupView(
        std::size_t layer_index,
        ParameterType type,
        Matrix& matrix
    )
        : layer_index_(layer_index),
          type_(type),
          matrix_(&matrix)
    {
    }

    std::size_t layer_index() const noexcept {
        return layer_index_;
    }

    ParameterType type() const noexcept {
        return type_;
    }

    int rows() const noexcept {
        return matrix_->rows;
    }

    int cols() const noexcept {
        return matrix_->cols;
    }

    std::size_t size() const noexcept {
        return matrix_->data.size();
    }

    float* data() noexcept {
        return matrix_->data.data();
    }

    const float* data() const noexcept {
        return matrix_->data.data();
    }

    Matrix& matrix() const noexcept {
        return *matrix_;
    }

private:
    std::size_t layer_index_;
    ParameterType type_;
    Matrix* matrix_;
};

class ParameterView {
public:
    explicit ParameterView(Network& network)
        : network_(network)
    {
    }

    std::vector<ParameterGroupView> groups() const {
        std::vector<ParameterGroupView> result;

        for (std::size_t i = 0; i < network_.layers.size(); ++i) {
            Dense& layer = network_.layers[i];

            result.emplace_back(
                i,
                ParameterType::Weights,
                layer.W
            );

            result.emplace_back(
                i,
                ParameterType::Biases,
                layer.b
            );
        }

        return result;
    }

private:
    Network& network_;
};

}
