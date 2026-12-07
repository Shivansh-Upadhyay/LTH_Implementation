
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <chrono>

#include <nnlib/nnlib.h>

#include "lth/experiment_config.h"
#include "lth/mnist_dataset.h"
#include "lth/imp_experiment.h"

int main(int argc, char *argv[])
{
    std::cout << "LTH-I: Iterative Magnitude Pruning\n";

    // 1. Configure the experiment.
    lth::ExperimentConfig config;
    config.training_iterations = 50000;
    config.evaluation_interval = 100;

    int pruning_rounds = 18;

    std::filesystem::path results_directory = "results/imp";

    // Optional command-line overrides for smoke tests.
    for (int i = 1; i < argc; ++i)
    {
        const std::string argument = argv[i];

        if (argument == "--iterations" && i + 1 < argc)
        {
            config.training_iterations = std::stoi(argv[++i]);
        }
        else if (argument == "--rounds" && i + 1 < argc)
        {
            pruning_rounds = std::stoi(argv[++i]);
        }
        else if (argument == "--output-dir" && i + 1 < argc)
        {
            results_directory = argv[++i];
        }
        else
        {
            throw std::invalid_argument(
                "Unknown or incomplete argument: " + argument);
        }
    }

    if (config.training_iterations <= 0 || pruning_rounds < 0)
    {
        throw std::invalid_argument(
            "Iterations must be positive and rounds cannot be negative.");
    }

    // 2. Prepare the output directory.

    if (std::filesystem::exists(results_directory))
    {
        throw std::runtime_error(
            "IMP results directory already exists: " +
            results_directory.string() +
            ". Rename or move it before running a new experiment.");
    }

    std::filesystem::create_directories(results_directory);

    // Open the experiment-wide CSV before training starts.
    const auto csv_path =
        results_directory / "evaluations.csv";

    std::ofstream csv(csv_path);

    if (!csv.is_open())
    {
        throw std::runtime_error(
            "Could not open IMP evaluation CSV");
    }

    csv << "round,iteration,validation_loss,"
           "validation_accuracy,test_loss,"
           "test_accuracy,is_new_best\n";

    csv << std::setprecision(9);
    csv.flush();

    // 3. Load and split MNIST.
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

    std::cout << "MNIST loaded successfully.\n";
    std::cout << "Training examples: "
              << train_images.rows << '\n';
    std::cout << "Validation examples: "
              << validation_images.rows << '\n';
    std::cout << "Test examples: "
              << dataset.test_images.rows << '\n';

    // 4. Initialize the original dense LeNet-300-100 network.
    Network network(config.seed);

    network.add(784, 300, Act::ReLU, Init::GlorotNormal);
    network.add(300, 100, Act::ReLU, Init::GlorotNormal);
    network.add(100, 10, Act::None, Init::GlorotNormal);

    // 5. Run iterative magnitude pruning.
    std::cout << "\nStarting IMP experiment.\n";
    std::cout << "Training runs: "
              << pruning_rounds + 1 << '\n';
    std::cout << "Pruning rounds: "
              << pruning_rounds << '\n';

    const auto experiment_start = std::chrono::steady_clock::now();

    auto experiment = lth::run_imp_experiment(
        network,
        train_images,
        train_labels,
        validation_images,
        validation_labels,
        dataset.test_images,
        dataset.test_labels,
        config,
        pruning_rounds,

        // Evaluation callback: print progress.
        [](const lth::IMPEvaluationRecord &record)
        {
            std::cout << "  Iteration: " << record.iteration
                      << " | Validation loss: "
                      << record.validation_loss
                      << " | Validation accuracy: "
                      << record.validation_accuracy * 100.0f
                      << "%"
                      << " | Test accuracy: "
                      << record.test_accuracy * 100.0f
                      << "%"
                      << (record.is_new_best
                              ? " | New best checkpoint"
                              : "")
                      << '\n';
        },

        // Round-completion callback: save results immediately.
        [&](const lth::IMPRoundResult &round)
        {
            const std::string round_name =
                "round_" +
                (round.round < 10
                     ? std::string("0")
                     : std::string()) +
                std::to_string(round.round);

            const auto round_directory =
                results_directory / round_name;

            std::filesystem::create_directories(
                round_directory);

            std::cout << "\nSaving " << round_name << '\n';

            // Save this round's evaluation records.
            for (const auto &evaluation : round.evaluations)
            {
                csv << round.round << ','
                    << evaluation.iteration << ','
                    << evaluation.validation_loss << ','
                    << evaluation.validation_accuracy << ','
                    << evaluation.test_loss << ','
                    << evaluation.test_accuracy << ','
                    << (evaluation.is_new_best ? 1 : 0)
                    << '\n';
            }

            // Save the best-validation checkpoint.
            if (!round.training.best_checkpoint)
            {
                throw std::runtime_error(
                    "Missing best checkpoint for " + round_name);
            }

            round.training.best_checkpoint->restore(network);

            network.save(
                (round_directory / "best_model.bin").string());

            // Save the final-training checkpoint.
            if (!round.training.final_checkpoint)
            {
                throw std::runtime_error(
                    "Missing final checkpoint for " + round_name);
            }

            round.training.final_checkpoint->restore(network);

            network.save(
                (round_directory / "final_model.bin").string());

            // Save the exact binary masks used in this round.
            const auto masks_path =
                round_directory / "masks.csv";

            std::ofstream masks_file(masks_path);

            if (!masks_file.is_open())
            {
                throw std::runtime_error(
                    "Could not open mask file: " +
                    masks_path.string());
            }

            masks_file << "layer,weight_index,active\n";

            for (std::size_t layer = 0;
                 layer < round.masks_per_layer.size();
                 ++layer)
            {
                const auto &mask =
                    round.masks_per_layer[layer];

                for (std::size_t index = 0;
                     index < mask.size();
                     ++index)
                {
                    masks_file << layer << ','
                               << index << ','
                               << static_cast<int>(mask[index])
                               << '\n';
                }
            }

            masks_file.close();

            if (!masks_file)
            {
                throw std::runtime_error(
                    "Failed while writing mask file: " +
                    masks_path.string());
            }

            // Make this round's evaluation records durable
            // before the next round begins.
            csv.flush();

            if (!csv)
            {
                throw std::runtime_error(
                    "Failed while writing IMP evaluation CSV");
            }

            std::cout << "  Active weights: "
                      << round.active_weights
                      << " / "
                      << round.total_weights
                      << '\n';

            std::cout << "  Saved checkpoints, masks, and evaluations.\n";
        });

    const auto experiment_end = std::chrono::steady_clock::now();

    const double elapsed_seconds =
        std::chrono::duration<double>(
            experiment_end - experiment_start)
            .count();

    std::cout << "\nTotal experiment runtime: "
              << elapsed_seconds << " seconds ("
              << elapsed_seconds / 60.0 << " minutes)\n";

    // 6. Close and verify the experiment-wide CSV.
    csv.close();

    if (!csv)
    {
        throw std::runtime_error(
            "Failed while closing IMP evaluation CSV");
    }

    std::cout << "\nIMP experiment results saved to "
              << results_directory << '\n';

    std::cout << "Completed "
              << experiment.rounds.size()
              << " training runs.\n";

    std::cout << "All pruning rounds completed.\n";

    return 0;
}
