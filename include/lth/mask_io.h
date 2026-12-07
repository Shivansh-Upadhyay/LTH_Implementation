
#pragma once

#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lth {

inline std::vector<std::vector<unsigned char>> load_masks_csv(
    const std::string& path,
    const std::vector<std::size_t>& expected_sizes)
{
    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error("Could not open mask CSV: " + path);
    }

    std::string line;

    if (!std::getline(file, line) ||
        line != "layer,weight_index,active") {
        throw std::runtime_error("Invalid mask CSV header");
    }

    std::vector<std::vector<unsigned char>> masks;
    std::vector<std::vector<unsigned char>> seen;

    for (std::size_t size : expected_sizes) {
        masks.emplace_back(size, 0);
        seen.emplace_back(size, 0);
    }

    std::size_t line_number = 1;

    while (std::getline(file, line)) {
        ++line_number;

        if (line.empty()) {
            continue;
        }

        std::istringstream row(line);
        std::string layer_text, index_text, active_text, extra;

        if (!std::getline(row, layer_text, ',') ||
            !std::getline(row, index_text, ',') ||
            !std::getline(row, active_text, ',') ||
            std::getline(row, extra, ',')) {
            throw std::runtime_error(
                "Malformed mask CSV row at line " +
                std::to_string(line_number));
        }

        std::size_t layer = std::stoull(layer_text);
        std::size_t index = std::stoull(index_text);
        std::size_t active = std::stoull(active_text);

        if (layer >= masks.size() ||
            index >= masks[layer].size() ||
            active > 1) {
            throw std::runtime_error(
                "Invalid mask entry at line " +
                std::to_string(line_number));
        }

        if (seen[layer][index]) {
            throw std::runtime_error(
                "Duplicate mask entry at line " +
                std::to_string(line_number));
        }

        masks[layer][index] =
            static_cast<unsigned char>(active);
        seen[layer][index] = 1;
    }

    for (std::size_t layer = 0; layer < seen.size(); ++layer) {
        for (unsigned char entry : seen[layer]) {
            if (!entry) {
                throw std::runtime_error(
                    "Mask CSV is missing entries for layer " +
                    std::to_string(layer));
            }
        }
    }

    return masks;
}

}
