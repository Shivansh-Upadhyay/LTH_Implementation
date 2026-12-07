
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nnlib/nnlib.h>

#include "lth/experiment_config.h"
#include "lth/mnist_dataset.h"
#include "lth/mask.h"
#include "lth/masked_training_loop.h"
#include "lth/metrics.h"

namespace
{

    std::vector<lth::BinaryMask> load_masks(
        const std::filesystem::path &path,
        const std::vector<std::size_t> &expected_sizes)
    {
        std::ifstream file(path);

        if (!file.is_open())
        {
            throw std::runtime_error(
                "Could not open mask file: " + path.string());
        }

        std::string line;

        if (!std::getline(file, line) ||
            line != "layer,weight_index,active")
        {
            throw std::runtime_error("Invalid mask CSV header");
        }

        std::vector<lth::BinaryMask> masks;
        masks.reserve(expected_sizes.size());

        for (std::size_t size : expected_sizes)
        {
            masks.emplace_back(size, true);
        }

        std::vector<std::vector<bool>> seen;
        seen.reserve(expected_sizes.size());

        for (std::size_t size : expected_sizes)
        {
            seen.emplace_back(size, false);
        }

        std::size_t entries = 0;

        while (std::getline(file, line))
        {
            if (line.empty())
            {
                continue;
            }

            std::istringstream row(line);
            std::string layer_text;
            std::string index_text;
            std::string active_text;
            std::string extra;

            if (!std::getline(row, layer_text, ',') ||
                !std::getline(row, index_text, ',') ||
                !std::getline(row, active_text, ',') ||
                std::getline(row, extra, ','))
            {
                throw std::runtime_error("Malformed mask CSV row");
            }

            const std::size_t layer =
                static_cast<std::size_t>(std::stoul(layer_text));
            const std::size_t index =
                static_cast<std::size_t>(std::stoul(index_text));
            const int active = std::stoi(active_text);

            if (layer >= expected_sizes.size() ||
                index >= expected_sizes[layer] ||
                (active != 0 && active != 1))
            {
                throw std::runtime_error(
                    "Mask CSV contains an invalid entry");
            }

            if (seen[layer][index])
            {
                throw std::runtime_error(
                    "Mask CSV contains a duplicate entry");
            }

            seen[layer][index] = true;

            if (active == 0)
            {
                masks[layer].deactivate(index);
            }

            ++entries;
        }

        std::size_t expected_total = 0;

        for (std::size_t layer = 0;
             layer < expected_sizes.size();
             ++layer)
        {
            expected_total += expected_sizes[layer];

            for (bool found : seen[layer])
            {
                if (!found)
                {
                    throw std::runtime_error(
                        "Mask CSV is missing entries");
                }
            }
        }

        if (entries != expected_total)
        {
            throw std::runtime_error(
                "Mask CSV entry count does not match expected size");
        }

        return masks;
    }

} // namespace

int main(int argc, char *argv[])
{
    std::cout << "LTH-I: Random-Reinitialization Control\n";

    lth::ExperimentConfig config;
    config.training_iterations = (argc > 1) ? std::stoi(argv[1]) : 50000;

    if (config.training_iterations <= 0)
    {
        throw std::invalid_argument("Training iterations must be positive");
    }
    config.evaluation_interval = 100;

    const int reinitialization_seed =
        (argc > 2) ? std::stoi(argv[2]) : 1007;

    // The round 07 mask is reused without modification.
    const std::filesystem::path mask_path =
        "results/imp_full/round_07/masks.csv";

    // Use a separate output directory for each additional initialization seed.
    const std::filesystem::path output_directory =
        (argc > 2)
            ? std::filesystem::path(
                  "results/reinit_control_round_07_seed_" +
                  std::to_string(reinitialization_seed))
            : std::filesystem::path(
                  "results/reinit_control_round_07");

    if (std::filesystem::exists(output_directory))
    {
        throw std::runtime_error(
            "Control output directory already exists: " +
            output_directory.string());
    }

    std::filesystem::create_directories(output_directory);

    // Load the same MNIST split used by the original experiment.
    auto dataset = lth::load_mnist_dataset(
        "../NNLib/data",
        config);

    auto &train_images =
        dataset.training_validation.train_images;
    auto &train_labels =
        dataset.training_validation.train_labels;

    auto &validation_images =
        dataset.training_validation.validation_images;
    auto &validation_labels =
        dataset.training_validation.validation_labels;

    // Validate and load the exact saved round 07 masks.
    const std::vector<std::size_t> layer_sizes = {
        784 * 300,
        300 * 100,
        100 * 10};

    auto masks = load_masks(mask_path, layer_sizes);

    std::size_t active_total = 0;

    for (const auto &mask : masks)
    {
        active_total += mask.active_count();
    }

    std::cout << "Loaded round 07 masks.\n";
    std::cout << "Active weights: "
              << active_total << " / 266200\n";

    // Construct a newly initialized network.
    // Seed 1007 differs from the original IMP seed (42).

    Network network(reinitialization_seed);

    network.add(784, 300, Act::ReLU, Init::GlorotNormal);
    network.add(300, 100, Act::ReLU, Init::GlorotNormal);
    network.add(100, 10, Act::None, Init::GlorotNormal);

    // A fresh optimizer ensures no optimizer state is carried over.
    Optimizer optimizer(Opt::Adam, config.learning_rate);

    const auto csv_path =
        output_directory / "evaluations.csv";

    std::ofstream csv(csv_path);

    if (!csv.is_open())
    {
        throw std::runtime_error(
            "Could not create control evaluation CSV");
    }

    csv << "iteration,validation_loss,validation_accuracy,"
           "is_new_best,test_loss,test_accuracy\n";
    csv << std::setprecision(9);
    csv.flush();

    std::cout << "\nStarting random-reinitialization control.\n";
    std::cout << "Training iterations: "
              << config.training_iterations << '\n';
    std::cout << "Evaluation interval: "
              << config.evaluation_interval << '\n';

    auto training = lth::run_masked_training_loop(
        network,
        optimizer,
        train_images,
        train_labels,
        validation_images,
        validation_labels,
        masks,
        config,
        config.seed + 7,

        [&](const lth::TrainingRecord &record, bool is_new_best)
        {
            // Test metrics are recorded but do not select checkpoints.
            const auto test_metrics = lth::evaluate(
                network,
                dataset.test_images,
                dataset.test_labels);

            csv << record.iteration << ','
                << record.validation_loss << ','
                << record.validation_accuracy << ','
                << (is_new_best ? 1 : 0) << ','
                << test_metrics.loss << ','
                << test_metrics.accuracy << '\n';

            csv.flush();

            if (!csv)
            {
                throw std::runtime_error(
                    "Failed while writing control evaluations");
            }

            std::cout << "  Iteration: " << record.iteration
                      << " | Validation accuracy: "
                      << record.validation_accuracy * 100.0f
                      << "%"
                      << " | Test accuracy: "
                      << test_metrics.accuracy * 100.0f
                      << "%"
                      << (is_new_best
                              ? " | New best checkpoint"
                              : "")
                      << '\n';
        });

    // Save the final 50,000-iteration model before restoring the best.
    if (!training.final_checkpoint ||
        !training.best_checkpoint)
    {
        throw std::runtime_error(
            "Training did not produce the expected checkpoints");
    }

    training.final_checkpoint->restore(network);
    network.save(
        (output_directory / "final_model.bin").string());

    // Restore the checkpoint selected by minimum validation loss.
    training.best_checkpoint->restore(network);
    network.save(
        (output_directory / "best_model.bin").string());

    const auto best_test_metrics = lth::evaluate(
        network,
        dataset.test_images,
        dataset.test_labels);

    csv.close();

    if (!csv)
    {
        throw std::runtime_error(
            "Failed while closing control evaluation CSV");
    }

    std::cout << "\nRandom-reinitialization control completed.\n";
    std::cout << "Best validation iteration: "
              << training.best_checkpoint->iteration() << '\n';
    std::cout << "Best validation loss: "
              << training.best_checkpoint->validation_loss() << '\n';
    std::cout << "Test accuracy at best validation checkpoint: "
              << best_test_metrics.accuracy * 100.0f
              << "%\n";
    std::cout << "Results saved to: "
              << output_directory << '\n';

    return 0;
}
