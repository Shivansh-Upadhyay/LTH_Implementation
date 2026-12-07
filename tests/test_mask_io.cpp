
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "lth/mask_io.h"

void write_csv(const std::string& path, const std::string& contents) {
    std::ofstream file(path);
    file << contents;
}

template <typename Function>
void expect_failure(Function function, const std::string& message) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }

    throw std::runtime_error(message);
}

int main() {
    using namespace lth;

    const std::vector<std::size_t> sizes = {3, 2};

    // 1. Valid CSV.
    write_csv("/tmp/lth_valid_mask.csv",
        "layer,weight_index,active\n"
        "0,0,1\n"
        "0,1,0\n"
        "0,2,1\n"
        "1,0,1\n"
        "1,1,0\n");

    auto masks = load_masks_csv("/tmp/lth_valid_mask.csv", sizes);

    if (masks.size() != 2 ||
        masks[0] != std::vector<unsigned char>({1, 0, 1}) ||
        masks[1] != std::vector<unsigned char>({1, 0})) {
        throw std::runtime_error("Valid mask loaded incorrectly");
    }

    // 2. Duplicate entry.
    write_csv("/tmp/lth_duplicate_mask.csv",
        "layer,weight_index,active\n"
        "0,0,1\n"
        "0,0,0\n");

    expect_failure(
        [&] { load_masks_csv("/tmp/lth_duplicate_mask.csv", sizes); },
        "Duplicate entry was not rejected");

    // 3. Missing entries.
    write_csv("/tmp/lth_missing_mask.csv",
        "layer,weight_index,active\n"
        "0,0,1\n");

    expect_failure(
        [&] { load_masks_csv("/tmp/lth_missing_mask.csv", sizes); },
        "Missing entries were not rejected");

    // 4. Invalid layer index.
    write_csv("/tmp/lth_invalid_layer_mask.csv",
        "layer,weight_index,active\n"
        "2,0,1\n");

    expect_failure(
        [&] { load_masks_csv("/tmp/lth_invalid_layer_mask.csv", sizes); },
        "Invalid layer index was not rejected");

    std::remove("/tmp/lth_valid_mask.csv");
    std::remove("/tmp/lth_duplicate_mask.csv");
    std::remove("/tmp/lth_missing_mask.csv");
    std::remove("/tmp/lth_invalid_layer_mask.csv");

    std::cout << "Mask IO tests passed.\n";
    return 0;
}
