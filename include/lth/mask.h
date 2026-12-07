#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace lth {

class BinaryMask {
public:
    explicit BinaryMask(std::size_t size, bool initially_active = true)
        : values_(size, initially_active ? 1 : 0)
    {
    }

    std::size_t size() const noexcept {
        return values_.size();
    }

    bool active(std::size_t index) const {
        return values_.at(index) != 0;
    }

    void deactivate(std::size_t index) {
        values_.at(index) = 0;
    }

    std::size_t active_count() const noexcept {
        std::size_t count = 0;

        for (unsigned char value : values_) {
            if (value != 0) {
                ++count;
            }
        }

        return count;
    }

    void apply(float* parameters, std::size_t parameter_count) const {
        if (parameter_count != values_.size()) {
            throw std::runtime_error(
                "BinaryMask: parameter count mismatch"
            );
        }

        for (std::size_t i = 0; i < values_.size(); ++i) {
            if (values_[i] == 0) {
                parameters[i] = 0.0f;
            }
        }
    }

private:
    std::vector<unsigned char> values_;
};

}