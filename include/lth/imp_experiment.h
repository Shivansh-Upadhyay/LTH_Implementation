
#pragma once

#include "lth/experiment_config.h"
#include "lth/initialization_snapshot.h"
#include "lth/parameter_view.h"
#include "lth/mask.h"
#include "lth/magnitude_pruner.h"
#include "lth/training_loop.h"
#include "lth/masked_training_loop.h"
#include "lth/metrics.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lth
{

    // Test-set metrics recorded at each validation evaluation.
    struct IMPEvaluationRecord
    {
        int iteration;
        float validation_loss;
        float validation_accuracy;
        float test_loss;
        float test_accuracy;
        bool is_new_best;
    };

    using IMPValidationCallback =
        std::function<void(const IMPEvaluationRecord &)>;

    // Results retained for one training round.
    struct IMPRoundResult
    {
        int round;

        // Number of active weights in each layer for this round.
        std::vector<std::size_t> active_weights_per_layer;

        // Exact binary masks used during this round, one per layer.
        std::vector<std::vector<unsigned char>> masks_per_layer;

        std::size_t total_weights = 0;
        std::size_t active_weights = 0;

        // Validation and test metrics at each evaluation.
        std::vector<IMPEvaluationRecord> evaluations;

        // Best-validation and final-training model checkpoints.
        TrainingLoopResult training;
    };

    using IMPRoundCallback =
    std::function<void(const IMPRoundResult&)>;

    struct IMPExperimentResult
    {
        std::vector<IMPRoundResult> rounds;
    };

    inline IMPExperimentResult run_imp_experiment(
        Network &network,
        Matrix &train_images,
        Matrix &train_labels,
        Matrix &validation_images,
        Matrix &validation_labels,
        Matrix &test_images,
        Matrix &test_labels,
        const ExperimentConfig &config,
        int pruning_rounds,
        IMPValidationCallback on_evaluation = {},
        IMPRoundCallback on_round_complete = {})
    {
        if (network.layers.empty())
        {
            throw std::invalid_argument(
                "IMP requires a network with at least one layer");
        }

        if (pruning_rounds < 0)
        {
            throw std::invalid_argument(
                "Number of pruning rounds cannot be negative");
        }

        if (train_images.rows != train_labels.rows ||
            validation_images.rows != validation_labels.rows ||
            test_images.rows != test_labels.rows ||
            train_images.rows == 0 ||
            validation_images.rows == 0 ||
            test_images.rows == 0)
        {
            throw std::invalid_argument(
                "Invalid training, validation, or test dataset");
        }

        if (config.batch_size <= 0 ||
            config.training_iterations <= 0 ||
            config.evaluation_interval <= 0)
        {
            throw std::invalid_argument(
                "Invalid training configuration");
        }

        // Preserve the original initialization of all weights and biases.
        InitializationSnapshot initial_snapshot{
            ParameterView(network)};

        // Create one cumulative binary mask for each layer's weights.
        std::vector<BinaryMask> masks;
        masks.reserve(network.layers.size());

        for (const Dense &layer : network.layers)
        {
            masks.emplace_back(layer.W.data.size());
        }

        IMPExperimentResult experiment;
        experiment.rounds.reserve(
            static_cast<std::size_t>(pruning_rounds) + 1);

        // Round 0 is dense training.
        // Each subsequent round trains the cumulatively pruned network.
        for (int round = 0; round <= pruning_rounds; ++round)
        {
            IMPRoundResult round_result;
            round_result.round = round;

            // Record the mask size and active count for this round.
            round_result.active_weights_per_layer.reserve(
                network.layers.size());

            round_result.masks_per_layer.reserve(network.layers.size());

            for (std::size_t layer_index = 0;
                 layer_index < network.layers.size();
                 ++layer_index)
            {
                const std::size_t layer_size =
                    network.layers[layer_index].W.data.size();

                std::size_t active_count = 0;

                for (std::size_t i = 0; i < layer_size; ++i)
                {
                    if (masks[layer_index].active(i))
                    {
                        ++active_count;
                    }
                }

                round_result.total_weights += layer_size;
                round_result.active_weights += active_count;

                round_result.active_weights_per_layer.push_back(
                    active_count);

                std::vector<unsigned char> layer_mask;
                layer_mask.reserve(layer_size);

                for (std::size_t i = 0; i < layer_size; ++i)
                {
                    layer_mask.push_back(
                        masks[layer_index].active(i) ? 1 : 0);
                }

                round_result.masks_per_layer.push_back(std::move(layer_mask));
            }

            // Use a deterministic but distinct shuffle seed per round.
            ExperimentConfig round_config = config;
            round_config.seed =
                config.seed + static_cast<std::uint32_t>(round);

            // A fresh optimizer resets Adam's state for every round.
            Optimizer optimizer(
                Opt::Adam,
                round_config.learning_rate);

            // Evaluate the test set at every validation evaluation.
            // Test metrics are recorded but never used for training,
            // checkpoint selection, or pruning.
            auto evaluation_callback =
                [&](const TrainingRecord &record, bool is_new_best)
            {
                EvaluationMetrics test_metrics = evaluate(
                    network,
                    test_images,
                    test_labels);

                IMPEvaluationRecord evaluation{
                    record.iteration,
                    record.validation_loss,
                    record.validation_accuracy,
                    test_metrics.loss,
                    test_metrics.accuracy,
                    is_new_best};

                round_result.evaluations.push_back(evaluation);

                if (on_evaluation)
                {
                    on_evaluation(evaluation);
                }
            };

            // The first round trains the original dense network.
            if (round == 0)
            {
                round_result.training = run_training_loop(
                    network,
                    optimizer,
                    train_images,
                    train_labels,
                    validation_images,
                    validation_labels,
                    round_config,
                    evaluation_callback);
            }
            else
            {
                // Subsequent rounds train using the cumulative masks.
                round_result.training = run_masked_training_loop(
                    network,
                    optimizer,
                    train_images,
                    train_labels,
                    validation_images,
                    validation_labels,
                    masks,
                    round_config,
                    round_config.seed,
                    evaluation_callback);
            }

            if (!round_result.training.best_checkpoint ||
                !round_result.training.final_checkpoint)
            {
                throw std::runtime_error(
                    "Training round did not produce both checkpoints");
            }

            // Save this round before proceeding to the next one.
            if (on_round_complete)
            {
                on_round_complete(round_result);
            }

            // Retain this round's results and checkpoints in memory.
            experiment.rounds.push_back(std::move(round_result));

            // No pruning is needed after the final requested round.
            if (round == pruning_rounds)
            {
                break;
            }

            // The training loop leaves the network at its final
            // training iteration. Prune those final trained weights.
            for (std::size_t layer_index = 0;
                 layer_index < network.layers.size();
                 ++layer_index)
            {
                const double pruning_fraction =
                    (layer_index + 1 == network.layers.size())
                        ? config.output_layer_pruning_fraction
                        : config.hidden_layer_pruning_fraction;

                MagnitudePruner::prune(
                    network.layers[layer_index].W.data.data(),
                    network.layers[layer_index].W.data.size(),
                    masks[layer_index],
                    pruning_fraction);
            }

            // Reset every parameter to its original initialization.
            // The cumulative masks are then applied to the weights.
            initial_snapshot.restore(ParameterView(network));
            apply_weight_masks(network, masks);
        }

        return experiment;
    }

}
