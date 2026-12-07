
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include <nnlib/nnlib.h>

#include "lth/experiment_config.h"
#include "lth/mnist_dataset.h"
#include "lth/training_loop.h"
#include "lth/metrics.h"

int main()
{
    std::cout << "LTH-I: Dense MNIST Baseline\n";

    // 1. Load and split MNIST.
    lth::ExperimentConfig config;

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

    // 2. Initialize the dense LeNet-300-100 network.
    Network network(config.seed);

    network.add(784, 300, Act::ReLU, Init::GlorotNormal);
    network.add(300, 100, Act::ReLU, Init::GlorotNormal);
    network.add(100, 10, Act::None, Init::GlorotNormal);

    // 3. Configure Adam.
    Optimizer optimizer(
        Opt::Adam,
        config.learning_rate);

    // Full dense baseline experiment.
    config.training_iterations = 50000;
    config.evaluation_interval = 100;

    // 4. Prepare the CSV output.
    const std::filesystem::path results_directory = "results";
    std::filesystem::create_directories(results_directory);

    const std::filesystem::path csv_path =
        results_directory / "dense_baseline.csv";

    // Never overwrite an existing experiment.
    if (std::filesystem::exists(csv_path))
    {
        throw std::runtime_error(
            "Results file already exists: " + csv_path.string() +
            ". Rename it or choose another filename before running.");
    }

    std::ofstream csv(csv_path);

    if (!csv.is_open())
    {
        throw std::runtime_error(
            "Could not open CSV results file: " + csv_path.string());
    }

    csv << "record_type,iteration,validation_loss,"
           "validation_accuracy,is_new_best,test_loss,test_accuracy\n";

    csv << std::setprecision(9);
    csv.flush();

    std::cout << "CSV output: " << csv_path << '\n';

    // 5. Train and save every validation evaluation immediately.
    auto training_result = lth::run_training_loop(
        network,
        optimizer,
        train_images,
        train_labels,
        validation_images,
        validation_labels,
        config,
        [&csv](const lth::TrainingRecord &record, bool is_new_best)
        {
            csv << "validation,"
                << record.iteration << ','
                << record.validation_loss << ','
                << record.validation_accuracy << ','
                << (is_new_best ? 1 : 0)
                << ",,\n";

            csv.flush();

            if (!csv)
            {
                throw std::runtime_error(
                    "Failed to write validation record to CSV");
            }

            std::cout << "Iteration: " << record.iteration
                      << " | Validation loss: "
                      << record.validation_loss
                      << " | Validation accuracy: "
                      << record.validation_accuracy * 100.0f
                      << "%"
                      << (is_new_best ? " | New best checkpoint" : "")
                      << '\n';
        });

    const auto &history = training_result.history;

    // 6. Find the best validation record.
    if (history.empty())
    {
        throw std::runtime_error(
            "Training produced no validation records");
    }

    const lth::TrainingRecord *best_record = &history.front();

    for (const auto &record : history)
    {
        if (record.validation_loss < best_record->validation_loss)
        {
            best_record = &record;
        }
    }

    std::cout << "\nBest validation checkpoint:\n";
    std::cout << "Iteration: " << best_record->iteration << '\n';
    std::cout << "Validation loss: "
              << best_record->validation_loss << '\n';
    std::cout << "Validation accuracy: "
              << best_record->validation_accuracy * 100.0f
              << "%\n";

    // 7. Evaluate the restored best-checkpoint model on the test set.

    if (!training_result.best_checkpoint)
    {
        throw std::runtime_error(
            "Training did not produce a best checkpoint");
    }

    // Restore the best-validation model for dense-baseline test evaluation.
    training_result.best_checkpoint->restore(network);

    lth::EvaluationMetrics test_metrics = lth::evaluate(
        network,
        dataset.test_images,
        dataset.test_labels);

    std::cout << "\nTest results at best validation checkpoint:\n";
    std::cout << "Test loss: " << test_metrics.loss << '\n';
    std::cout << "Test accuracy: "
              << test_metrics.accuracy * 100.0f << "%\n";

    // 8. Save the final test results and best checkpoint summary.
    csv << "final_test,"
        << best_record->iteration << ','
        << best_record->validation_loss << ','
        << best_record->validation_accuracy
        << ",,"
        << test_metrics.loss << ','
        << test_metrics.accuracy << '\n';

    csv.flush();

    if (!csv)
    {
        throw std::runtime_error(
            "Failed to write final test results to CSV");
    }

    csv.close();

    std::cout << "\nCSV results saved successfully.\n";
    std::cout << "Dense baseline experiment completed.\n";

    return 0;
}
