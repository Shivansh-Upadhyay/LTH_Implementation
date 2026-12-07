
#include <iostream>
#include <vector>
#include <random>
#include <cmath>

#include <nnlib/nnlib.h>

#include "lth/mask.h"
#include "lth/magnitude_pruner.h"
#include "lth/parameter_view.h"
#include "lth/initialization_snapshot.h"
#include "lth/experiment_config.h"
#include "lth/dataset_split.h"
#include "lth/mnist_dataset.h"
#include "lth/minibatch.h"
#include "lth/training.h"
#include "lth/metrics.h"
#include "lth/training_loop.h"
#include "lth/masked_training_loop.h"
#include "lth/model_checkpoint.h"
#include "lth/imp_experiment.h"

int main()
{
    // Test 1: Dataset splitting
    {
        Matrix images(10, 2);
        Matrix labels(10, 1);

        for (int i = 0; i < 10; ++i)
        {
            images.at(i, 0) = static_cast<float>(i);
            images.at(i, 1) = static_cast<float>(i + 100);
            labels.at(i, 0) = static_cast<float>(i);
        }

        auto split = lth::split_dataset(images, labels, 8, 2, 42);

        bool sizes_correct =
            split.train_images.rows == 8 &&
            split.train_labels.rows == 8 &&
            split.validation_images.rows == 2 &&
            split.validation_labels.rows == 2;

        bool pairing_correct = true;

        for (int i = 0; i < split.train_images.rows; ++i)
        {
            if (split.train_images.at(i, 0) !=
                split.train_labels.at(i, 0))
            {
                pairing_correct = false;
            }
        }

        for (int i = 0; i < split.validation_images.rows; ++i)
        {
            if (split.validation_images.at(i, 0) !=
                split.validation_labels.at(i, 0))
            {
                pairing_correct = false;
            }
        }

        auto repeated = lth::split_dataset(images, labels, 8, 2, 42);

        bool reproducible =
            split.train_images.data == repeated.train_images.data &&
            split.validation_images.data == repeated.validation_images.data;

        std::cout << "Dataset split sizes correct: "
                  << std::boolalpha << sizes_correct << '\n';
        std::cout << "Image-label pairing preserved: "
                  << pairing_correct << '\n';
        std::cout << "Split reproducible with same seed: "
                  << reproducible << '\n';

        if (!sizes_correct || !pairing_correct || !reproducible)
        {
            return 1;
        }
    }

    // Test 2: MNIST loading
    {
        lth::ExperimentConfig config;

        auto dataset = lth::load_mnist_dataset(
            "../../NNLib/data",
            config);

        bool sizes_correct =
            dataset.training_validation.train_images.rows == 55000 &&
            dataset.training_validation.train_labels.rows == 55000 &&
            dataset.training_validation.validation_images.rows == 5000 &&
            dataset.training_validation.validation_labels.rows == 5000 &&
            dataset.test_images.rows == 10000 &&
            dataset.test_labels.rows == 10000;

        bool dimensions_correct =
            dataset.training_validation.train_images.cols == 784 &&
            dataset.training_validation.train_labels.cols == 10 &&
            dataset.test_images.cols == 784 &&
            dataset.test_labels.cols == 10;

        std::cout << "MNIST dataset sizes correct: "
                  << sizes_correct << '\n';
        std::cout << "MNIST dimensions correct: "
                  << dimensions_correct << '\n';

        if (!sizes_correct || !dimensions_correct)
        {
            return 1;
        }
    }

    // Test 3: Mini-batch creation
    {
        Matrix images(10, 2);
        Matrix labels(10, 1);

        for (int i = 0; i < 10; ++i)
        {
            images.at(i, 0) = static_cast<float>(i);
            images.at(i, 1) = static_cast<float>(i + 100);
            labels.at(i, 0) = static_cast<float>(i);
        }

        std::mt19937 generator(42);
        auto indices = lth::make_shuffled_indices(10, generator);

        auto first_batch = lth::make_mini_batch(
            images, labels, indices, 0, 6);

        auto final_batch = lth::make_mini_batch(
            images, labels, indices, 6, 6);

        bool sizes_correct =
            first_batch.images.rows == 6 &&
            first_batch.labels.rows == 6 &&
            final_batch.images.rows == 4 &&
            final_batch.labels.rows == 4;

        bool pairing_correct = true;

        for (int i = 0; i < first_batch.images.rows; ++i)
        {
            if (first_batch.images.at(i, 0) !=
                first_batch.labels.at(i, 0))
            {
                pairing_correct = false;
            }
        }

        for (int i = 0; i < final_batch.images.rows; ++i)
        {
            if (final_batch.images.at(i, 0) !=
                final_batch.labels.at(i, 0))
            {
                pairing_correct = false;
            }
        }

        std::cout << "Mini-batch sizes correct: "
                  << sizes_correct << '\n';
        std::cout << "Mini-batch image-label pairing preserved: "
                  << pairing_correct << '\n';

        if (!sizes_correct || !pairing_correct)
        {
            return 1;
        }
    }

    // Test 4: One training step
    {
        Network network(1);

        network.add(2, 4, Act::ReLU, Init::GlorotNormal);
        network.add(4, 2, Act::None, Init::GlorotNormal);

        Optimizer optimizer(Opt::Adam, 0.01f);

        Matrix images(4, 2);
        Matrix labels(4, 2);

        images.at(0, 0) = 0.1f;
        images.at(0, 1) = 0.2f;
        images.at(1, 0) = 0.3f;
        images.at(1, 1) = 0.4f;
        images.at(2, 0) = 0.5f;
        images.at(2, 1) = 0.6f;
        images.at(3, 0) = 0.7f;
        images.at(3, 1) = 0.8f;

        labels.at(0, 0) = 1.0f;
        labels.at(1, 1) = 1.0f;
        labels.at(2, 0) = 1.0f;
        labels.at(3, 1) = 1.0f;

        auto original_weights = network.layers[0].W.data;

        float loss = lth::train_batch(
            network,
            optimizer,
            images,
            labels);

        bool loss_valid =
            std::isfinite(loss) && loss >= 0.0f;

        bool weights_updated =
            original_weights != network.layers[0].W.data;

        std::cout << "Training loss is valid: "
                  << loss_valid << '\n';

        std::cout << "Training updated weights: "
                  << weights_updated << '\n';

        if (!loss_valid || !weights_updated)
        {
            return 1;
        }
    }

    // Test: Masked mini-batch training
    {
        Network network(1);

        network.add(2, 4, Act::None, Init::GlorotNormal);
        network.add(4, 2, Act::None, Init::GlorotNormal);

        Optimizer optimizer(Opt::Adam, 0.01f);

        Matrix images(4, 2);
        Matrix labels(4, 2);

        images.at(0, 0) = 0.1f;
        images.at(0, 1) = 0.2f;
        images.at(1, 0) = 0.3f;
        images.at(1, 1) = 0.4f;
        images.at(2, 0) = 0.5f;
        images.at(2, 1) = 0.6f;
        images.at(3, 0) = 0.7f;
        images.at(3, 1) = 0.8f;

        labels.at(0, 0) = 1.0f;
        labels.at(1, 1) = 1.0f;
        labels.at(2, 0) = 1.0f;
        labels.at(3, 1) = 1.0f;

        // Create one mask for each network layer.
        std::vector<lth::BinaryMask> masks;

        for (const auto &layer : network.layers)
        {
            masks.emplace_back(layer.W.data.size());
        }

        // Deliberately make one weight nonzero, then prune it.
        network.layers[0].W.data[0] = 0.5f;
        masks[0].deactivate(0);

        // Save the original weights for comparison.
        auto original_weights_0 = network.layers[0].W.data;
        auto original_weights_1 = network.layers[1].W.data;

        float loss = lth::train_batch_masked(
            network,
            optimizer,
            images,
            labels,
            masks);

        bool loss_valid = std::isfinite(loss) && loss >= 0.0f;

        // The pruned weight must remain exactly zero.
        bool masked_weight_zero =
            network.layers[0].W.data[0] == 0.0f;

        // At least one surviving weight must change.
        bool active_weight_updated = false;

        for (std::size_t i = 0; i < original_weights_0.size(); ++i)
        {
            if (masks[0].active(i) &&
                original_weights_0[i] != network.layers[0].W.data[i])
            {
                active_weight_updated = true;
            }
        }

        for (std::size_t i = 0; i < original_weights_1.size(); ++i)
        {
            if (masks[1].active(i) &&
                original_weights_1[i] != network.layers[1].W.data[i])
            {
                active_weight_updated = true;
            }
        }

        std::cout << "Masked training loss is valid: "
                  << loss_valid << '\n';

        std::cout << "Pruned weight remains zero: "
                  << masked_weight_zero << '\n';

        std::cout << "Surviving weights are updated: "
                  << active_weight_updated << '\n';

        if (!loss_valid || !masked_weight_zero || !active_weight_updated)
        {
            return 1;
        }
    }

    // Test: Evaluation metrics
    {
        Network network(1);

        network.add(2, 2, Act::None, Init::GlorotNormal);

        // Set weights to make the expected predictions unambiguous.
        network.layers[0].W.data[0] = 4.0f;
        network.layers[0].W.data[1] = 0.0f;
        network.layers[0].W.data[2] = 0.0f;
        network.layers[0].W.data[3] = 4.0f;

        Matrix images(2, 2);
        Matrix labels(2, 2);

        images.at(0, 0) = 1.0f;
        images.at(1, 1) = 1.0f;

        labels.at(0, 0) = 1.0f;
        labels.at(1, 1) = 1.0f;

        auto original_weights = network.layers[0].W.data;

        lth::EvaluationMetrics metrics =
            lth::evaluate(network, images, labels);

        bool loss_valid =
            std::isfinite(metrics.loss) && metrics.loss >= 0.0f;

        bool accuracy_correct =
            metrics.accuracy == 1.0f;

        bool weights_unchanged =
            original_weights == network.layers[0].W.data;

        std::cout << "Evaluation loss is valid: "
                  << loss_valid << '\n';

        std::cout << "Evaluation accuracy is 100%: "
                  << accuracy_correct << '\n';

        std::cout << "Evaluation leaves weights unchanged: "
                  << weights_unchanged << '\n';

        if (!loss_valid || !accuracy_correct || !weights_unchanged)
        {
            return 1;
        }
    }

    // Test: Model checkpoint restoration
    {
        Network network(1);
        network.add(2, 2, Act::None, Init::GlorotNormal);

        // Set known parameter values.
        network.layers[0].W.data = {
            1.0f, 2.0f,
            3.0f, 4.0f};

        network.layers[0].b.data = {
            5.0f, 6.0f};

        const auto original_weights = network.layers[0].W.data;
        const auto original_biases = network.layers[0].b.data;

        // Capture the model.
        lth::ModelCheckpoint checkpoint(network, 10, 0.25f);

        // Change the model parameters.
        for (float &value : network.layers[0].W.data)
        {
            value = -1.0f;
        }

        for (float &value : network.layers[0].b.data)
        {
            value = -1.0f;
        }

        // Restore the captured model.
        checkpoint.restore(network);

        bool weights_restored =
            network.layers[0].W.data == original_weights;

        bool biases_restored =
            network.layers[0].b.data == original_biases;

        bool metadata_correct =
            checkpoint.iteration() == 10 &&
            checkpoint.validation_loss() == 0.25f;

        std::cout << "Checkpoint restores weights: "
                  << weights_restored << '\n';

        std::cout << "Checkpoint restores biases: "
                  << biases_restored << '\n';

        std::cout << "Checkpoint metadata is correct: "
                  << metadata_correct << '\n';

        if (!weights_restored ||
            !biases_restored ||
            !metadata_correct)
        {
            return 1;
        }
    }

    // Test: Training loop
    {
        Network network(1);
        network.add(2, 2, Act::None, Init::GlorotNormal);

        Optimizer optimizer(Opt::Adam, 0.01f);

        // Five small training examples.
        Matrix train_images(5, 2);
        Matrix train_labels(5, 2);

        for (int i = 0; i < 5; ++i)
        {
            train_images.at(i, 0) = 0.1f * (i + 1);
            train_images.at(i, 1) = 0.2f * (i + 1);
            train_labels.at(i, i % 2) = 1.0f;
        }

        // Two validation examples.
        Matrix validation_images(2, 2);
        Matrix validation_labels(2, 2);

        validation_images.at(0, 0) = 0.5f;
        validation_images.at(0, 1) = 0.2f;
        validation_images.at(1, 0) = 0.2f;
        validation_images.at(1, 1) = 0.5f;

        validation_labels.at(0, 0) = 1.0f;
        validation_labels.at(1, 1) = 1.0f;

        // Use a short run instead of the full 50,000 iterations.
        lth::ExperimentConfig config;
        config.batch_size = 3;
        config.training_iterations = 5;
        config.evaluation_interval = 2;

        auto training_result = lth::run_training_loop(
            network,
            optimizer,
            train_images,
            train_labels,
            validation_images,
            validation_labels,
            config);

        const auto &history = training_result.history;

        // Evaluations should occur at iterations 2, 4, and 5.
        bool history_correct =
            history.size() == 3 &&
            history[0].iteration == 2 &&
            history[1].iteration == 4 &&
            history[2].iteration == 5;

        bool metrics_valid = true;

        for (const auto &record : history)
        {
            if (!std::isfinite(record.validation_loss) ||
                !std::isfinite(record.validation_accuracy) ||
                record.validation_accuracy < 0.0f ||
                record.validation_accuracy > 1.0f)
            {
                metrics_valid = false;
            }
        }

        // Verify that the network was restored to its best validation checkpoint.
        // Verify that both checkpoints were preserved.
        bool checkpoints_exist =
            training_result.final_checkpoint != nullptr &&
            training_result.best_checkpoint != nullptr;

        bool final_checkpoint_correct = false;
        bool best_checkpoint_correct = false;
        bool final_checkpoint_restores_correctly = false;

        if (checkpoints_exist)
        {
            // The final checkpoint must represent iteration 5.
            final_checkpoint_correct =
                training_result.final_checkpoint->iteration() == 5 &&
                std::abs(
                    training_result.final_checkpoint->validation_loss() -
                    history.back().validation_loss) < 1e-6f;

            // Find the iteration with minimum validation loss.
            const lth::TrainingRecord *best_record = &history.front();

            for (const auto &record : history)
            {
                if (record.validation_loss < best_record->validation_loss)
                {
                    best_record = &record;
                }
            }

            best_checkpoint_correct =
                training_result.best_checkpoint->iteration() ==
                best_record->iteration;

            // Explicitly restore the best checkpoint and verify its metrics.
            training_result.best_checkpoint->restore(network);

            auto restored_metrics = lth::evaluate(
                network,
                validation_images,
                validation_labels);

            best_checkpoint_correct =
                best_checkpoint_correct &&
                std::abs(
                    restored_metrics.loss -
                    best_record->validation_loss) < 1e-6f;

            // Restore the final checkpoint and verify its validation loss.
            final_checkpoint_restores_correctly = false;

            training_result.final_checkpoint->restore(network);

            auto final_restored_metrics = lth::evaluate(
                network,
                validation_images,
                validation_labels);

            final_checkpoint_restores_correctly =
                std::abs(
                    final_restored_metrics.loss -
                    training_result.final_checkpoint->validation_loss()) < 1e-6f;
        }

        std::cout << "Training loop preserves both checkpoints: "
                  << checkpoints_exist << '\n';

        std::cout << "Final checkpoint is correct: "
                  << final_checkpoint_correct << '\n';

        std::cout << "Best validation checkpoint is correct: "
                  << best_checkpoint_correct << '\n';

        std::cout << "Training loop evaluation schedule correct: "
                  << history_correct << '\n';

        std::cout << "Training loop metrics are valid: "
                  << metrics_valid << '\n';

        std::cout << "Final checkpoint restores correctly: "
                  << final_checkpoint_restores_correctly << '\n';

        if (!history_correct || !metrics_valid ||
            !checkpoints_exist || !final_checkpoint_correct ||
            !best_checkpoint_correct || !final_checkpoint_restores_correctly)
        {
            return 1;
        }
    }

    // Test: Masked training loop
    {
        Network network(1);
        network.add(2, 2, Act::None, Init::GlorotNormal);

        Optimizer optimizer(Opt::Adam, 0.01f);

        // Five small training examples.
        Matrix train_images(5, 2);
        Matrix train_labels(5, 2);

        for (int i = 0; i < 5; ++i)
        {
            train_images.at(i, 0) = 0.1f * (i + 1);
            train_images.at(i, 1) = 0.2f * (i + 1);
            train_labels.at(i, i % 2) = 1.0f;
        }

        // Two validation examples.
        Matrix validation_images(2, 2);
        Matrix validation_labels(2, 2);

        validation_images.at(0, 0) = 0.5f;
        validation_images.at(0, 1) = 0.2f;
        validation_images.at(1, 0) = 0.2f;
        validation_images.at(1, 1) = 0.5f;

        validation_labels.at(0, 0) = 1.0f;
        validation_labels.at(1, 1) = 1.0f;

        // Create a mask and prune the first weight.
        std::vector<lth::BinaryMask> masks;
        masks.emplace_back(network.layers[0].W.data.size());
        masks[0].deactivate(0);

        // Deliberately set the pruned weight to a nonzero value.
        network.layers[0].W.data[0] = 0.5f;

        // Use a short run for testing.
        lth::ExperimentConfig config;
        config.batch_size = 3;
        config.training_iterations = 5;
        config.evaluation_interval = 2;

        auto training_result = lth::run_masked_training_loop(
            network,
            optimizer,
            train_images,
            train_labels,
            validation_images,
            validation_labels,
            masks,
            config,
            42);

        // Evaluations should occur at iterations 2, 4, and 5.
        bool history_correct =
            training_result.history.size() == 3 &&
            training_result.history[0].iteration == 2 &&
            training_result.history[1].iteration == 4 &&
            training_result.history[2].iteration == 5;

        // The pruned weight must remain exactly zero.
        bool masked_weight_zero =
            network.layers[0].W.data[0] == 0.0f;

        // Both checkpoints should exist.
        bool checkpoints_exist =
            training_result.final_checkpoint != nullptr &&
            training_result.best_checkpoint != nullptr;

        // Restoring either checkpoint must preserve the mask.
        bool checkpoints_preserve_mask = false;

        if (checkpoints_exist)
        {
            training_result.best_checkpoint->restore(network);

            bool best_preserves_mask =
                network.layers[0].W.data[0] == 0.0f;

            training_result.final_checkpoint->restore(network);

            bool final_preserves_mask =
                network.layers[0].W.data[0] == 0.0f;

            checkpoints_preserve_mask =
                best_preserves_mask && final_preserves_mask;
        }

        std::cout << "Masked training loop evaluation schedule correct: "
                  << history_correct << '\n';

        std::cout << "Masked training loop keeps pruned weight zero: "
                  << masked_weight_zero << '\n';

        std::cout << "Masked training loop creates both checkpoints: "
                  << checkpoints_exist << '\n';

        std::cout << "Masked checkpoints preserve the mask: "
                  << checkpoints_preserve_mask << '\n';

        if (!history_correct ||
            !masked_weight_zero ||
            !checkpoints_exist ||
            !checkpoints_preserve_mask)
        {
            return 1;
        }
    }

    // Test: Iterative Magnitude Pruning experiment
    {
        Network network(42);
        network.add(2, 3, Act::ReLU, Init::GlorotNormal);
        network.add(3, 2, Act::None, Init::GlorotNormal);

        Matrix train_images(4, 2);
        Matrix train_labels(4, 2);

        train_images.at(0, 0) = 1.0f;
        train_images.at(1, 1) = 1.0f;
        train_images.at(2, 0) = 0.5f;
        train_images.at(2, 1) = 0.5f;
        train_images.at(3, 0) = 0.8f;
        train_images.at(3, 1) = 0.2f;

        train_labels.at(0, 0) = 1.0f;
        train_labels.at(1, 1) = 1.0f;
        train_labels.at(2, 0) = 1.0f;
        train_labels.at(3, 1) = 1.0f;

        Matrix validation_images(2, 2);
        Matrix validation_labels(2, 2);
        validation_images.at(0, 0) = 1.0f;
        validation_images.at(1, 1) = 1.0f;
        validation_labels.at(0, 0) = 1.0f;
        validation_labels.at(1, 1) = 1.0f;

        Matrix test_images(2, 2);
        Matrix test_labels(2, 2);
        test_images.at(0, 0) = 0.7f;
        test_images.at(1, 1) = 0.7f;
        test_labels.at(0, 0) = 1.0f;
        test_labels.at(1, 1) = 1.0f;

        lth::ExperimentConfig config;
        config.batch_size = 2;
        config.training_iterations = 3;
        config.evaluation_interval = 2;
        config.hidden_layer_pruning_fraction = 0.20;
        config.output_layer_pruning_fraction = 0.10;

        int callback_count = 0;

        auto result = lth::run_imp_experiment(
            network,
            train_images,
            train_labels,
            validation_images,
            validation_labels,
            test_images,
            test_labels,
            config,
            1,
            [&](const lth::IMPEvaluationRecord &)
            {
                ++callback_count;
            });

        bool round_count_correct = result.rounds.size() == 2;

        bool evaluation_count_correct =
            round_count_correct &&
            result.rounds[0].evaluations.size() == 2 &&
            result.rounds[1].evaluations.size() == 2 &&
            callback_count == 4;

        bool initial_weights_correct =
            round_count_correct &&
            result.rounds[0].total_weights == 12 &&
            result.rounds[0].active_weights == 12;

        bool pruning_count_correct =
            round_count_correct &&
            result.rounds[1].total_weights == 12 &&
            result.rounds[1].active_weights == 11 &&
            result.rounds[1].active_weights_per_layer.size() == 2 &&
            result.rounds[1].active_weights_per_layer[0] == 5 &&
            result.rounds[1].active_weights_per_layer[1] == 6;

        bool checkpoints_exist =
            round_count_correct &&
            result.rounds[0].training.best_checkpoint != nullptr &&
            result.rounds[0].training.final_checkpoint != nullptr &&
            result.rounds[1].training.best_checkpoint != nullptr &&
            result.rounds[1].training.final_checkpoint != nullptr;

        bool masked_weights_correct = false;

        if (round_count_correct && checkpoints_exist)
        {
            result.rounds[1].training.final_checkpoint->restore(network);

            std::size_t hidden_zero_count = 0;
            std::size_t output_zero_count = 0;

            for (float weight : network.layers[0].W.data)
            {
                if (weight == 0.0f)
                {
                    ++hidden_zero_count;
                }
            }

            for (float weight : network.layers[1].W.data)
            {
                if (weight == 0.0f)
                {
                    ++output_zero_count;
                }
            }

            masked_weights_correct =
                hidden_zero_count == 1 &&
                output_zero_count == 0;
        }

        std::cout << "IMP creates the requested rounds: "
                  << round_count_correct << '\n';
        std::cout << "IMP evaluation schedule and callbacks correct: "
                  << evaluation_count_correct << '\n';
        std::cout << "IMP dense round weight count correct: "
                  << initial_weights_correct << '\n';
        std::cout << "IMP pruning round weight count correct: "
                  << pruning_count_correct << '\n';
        std::cout << "IMP retains both checkpoints per round: "
                  << checkpoints_exist << '\n';
        std::cout << "IMP masked weights remain zero: "
                  << masked_weights_correct << '\n';

        if (!round_count_correct ||
            !evaluation_count_correct ||
            !initial_weights_correct ||
            !pruning_count_correct ||
            !checkpoints_exist ||
            !masked_weights_correct)
        {
            return 1;
        }
    }

    return 0;
}
