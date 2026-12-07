
#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "parameter_view.h"

namespace lth {

struct SnapshotGroup {
    std::size_t layer_index;
    ParameterType type;
    int rows;
    int cols;
    std::vector<float> values;
};

class InitializationSnapshot {
public:
    explicit InitializationSnapshot(const ParameterView& view) {
        const auto groups = view.groups();

        for (const auto& group : groups) {
            SnapshotGroup snapshot{
                group.layer_index(),
                group.type(),
                group.rows(),
                group.cols(),
                std::vector<float>(
                    group.data(),
                    group.data() + group.size()
                )
            };

            groups_.push_back(std::move(snapshot));
        }
    }

    void restore(const ParameterView& view) const {
        auto current_groups = view.groups();

        if (current_groups.size() != groups_.size()) {
            throw std::runtime_error(
                "InitializationSnapshot: parameter group count mismatch"
            );
        }

        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const auto& source = groups_[i];
            auto& destination = current_groups[i];

            if (source.layer_index != destination.layer_index() ||
                source.type != destination.type() ||
                source.rows != destination.rows() ||
                source.cols != destination.cols() ||
                source.values.size() != destination.size()) {
                throw std::runtime_error(
                    "InitializationSnapshot: parameter structure mismatch"
                );
            }

            for (std::size_t j = 0; j < source.values.size(); ++j) {
                destination.matrix().data[j] = source.values[j];
            }
        }
    }

    std::size_t group_count() const noexcept {
        return groups_.size();
    }

private:
    std::vector<SnapshotGroup> groups_;
};

}
