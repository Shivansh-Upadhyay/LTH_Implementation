
#pragma once

#include "lth/experiment_config.h"
#include "lth/minibatch.h"
#include "lth/training.h"
#include "lth/metrics.h"
#include "lth/model_checkpoint.h"

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace lth
{

    struct TrainingRecord
    {
        int iteration;
        float validation_loss;
        float validation_accuracy;
    };

    using ValidationCallback =
        std::function<void(const TrainingRecord &, bool)>;

    struct TrainingLoopResult
    {
        std::vector<TrainingRecord> history;

        // Parameters at the final training iteration.
        std::unique_ptr<ModelCheckpoint> final_checkpoint;

        // Parameters at the iteration with minimum validation loss.
        std::unique_ptr<ModelCheckpoint> best_checkpoint;
    };

    inline TrainingLoopResult run_training_loop(
        Network &network,
        Optimizer &optimizer,
        Matrix &train_images,
        Matrix &train_labels,
        Matrix &validation_images,
        Matrix &validation_labels,
        const ExperimentConfig &config,
        ValidationCallback on_validation = {})
    {
        if (train_images.rows != train_labels.rows ||
            validation_images.rows != validation_labels.rows ||
            train_images.rows == 0 ||
            validation_images.rows == 0)
        {
            throw std::invalid_argument(
                "Invalid training or validation dataset");
        }

        if (config.batch_size <= 0 ||
            config.training_iterations <= 0 ||
            config.evaluation_interval <= 0)
        {
            throw std::invalid_argument(
                "Invalid training configuration");
        }

        std::mt19937 generator(config.seed);

        std::vector<std::size_t> indices;
        std::size_t position = 0;

        TrainingLoopResult result;

        float best_validation_loss =
            std::numeric_limits<float>::infinity();

        for (int iteration = 1;
             iteration <= config.training_iterations;
             ++iteration)
        {
            // Shuffle the dataset at the beginning of each epoch.
            if (indices.empty() || position >= indices.size())
            {
                indices = make_shuffled_indices(
                    static_cast<std::size_t>(train_images.rows),
                    generator);

                position = 0;
            }

            // Create the next mini-batch.
            MiniBatch batch = make_mini_batch(
                train_images,
                train_labels,
                indices,
                position,
                static_cast<std::size_t>(config.batch_size));

            position += static_cast<std::size_t>(batch.images.rows);

            // Perform one training iteration.
            train_batch(
                network,
                optimizer,
                batch.images,
                batch.labels);

            // Evaluate periodically and on the final iteration.
            if (iteration % config.evaluation_interval == 0 ||
                iteration == config.training_iterations)
            {
                EvaluationMetrics metrics = evaluate(
                    network,
                    validation_images,
                    validation_labels);

                TrainingRecord record{
                    iteration,
                    metrics.loss,
                    metrics.accuracy};

                result.history.push_back(record);

                // Preserve the model whenever validation loss improves.
                bool is_new_best = false;

                if (metrics.loss < best_validation_loss)
                {
                    best_validation_loss = metrics.loss;
                    is_new_best = true;

                    result.best_checkpoint =
                        std::make_unique<ModelCheckpoint>(
                            network,
                            iteration,
                            metrics.loss);
                }

                // Preserve the model at the final training iteration.
                if (iteration == config.training_iterations)
                {
                    result.final_checkpoint =
                        std::make_unique<ModelCheckpoint>(
                            network,
                            iteration,
                            metrics.loss);
                }

                // Notify the caller immediately after each evaluation.
                if (on_validation)
                {
                    on_validation(record, is_new_best);
                }
            }
        }

        // Deliberately leave the network at its final training state.
        // Callers can explicitly restore either checkpoint as needed.

        return result;
    }

}
