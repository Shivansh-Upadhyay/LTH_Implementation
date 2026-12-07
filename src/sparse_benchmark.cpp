
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

#include <nnlib/nnlib.h>

#include "lth/experiment_config.h"
#include "lth/mask_io.h"
#include "lth/mnist_dataset.h"
#include "lth/sparse_conversion.h"

namespace
{

    using Clock = std::chrono::steady_clock;

    int kRound = 7;
    constexpr int kWarmupIterations = 100;
    constexpr int kIterationsPerBlock = 1000;
    constexpr int kMeasurementBlocks = 5;

    volatile double benchmark_sink = 0.0;

    struct TimingResult
    {
        double median_us = 0.0;
        double mean_us = 0.0;
        double stddev_us = 0.0;
        double throughput = 0.0;
    };

    Matrix dense_forward(Network &network, const Matrix &input)
    {
        Matrix output = input;

        for (Dense &layer : network.layers)
        {
            output = layer.forward(output);
        }

        return output;
    }

    double median(std::vector<double> values)
    {
        std::sort(values.begin(), values.end());

        const std::size_t middle = values.size() / 2;

        if (values.size() % 2 == 0)
        {
            return (values[middle - 1] + values[middle]) / 2.0;
        }

        return values[middle];
    }

    template <typename ForwardFunction>
    void warmup(ForwardFunction forward)
    {
        for (int i = 0; i < kWarmupIterations; ++i)
        {
            Matrix output = forward();
            benchmark_sink =
                benchmark_sink + static_cast<double>(output.data.back());
        }
    }

    template <typename ForwardFunction>
    double measure_block(ForwardFunction forward)
    {
        const auto start = Clock::now();

        for (int iteration = 0;
             iteration < kIterationsPerBlock;
             ++iteration)
        {
            Matrix output = forward();

            benchmark_sink =
                benchmark_sink + static_cast<double>(output.data.back());
        }

        const auto finish = Clock::now();

        const double elapsed_seconds =
            std::chrono::duration<double>(finish - start).count();

        return elapsed_seconds * 1.0e6 / kIterationsPerBlock;
    }

    TimingResult summarize_timings(
        const std::vector<double> &block_latencies,
        int batch_size)
    {

        const double mean =
            std::accumulate(
                block_latencies.begin(),
                block_latencies.end(),
                0.0) /
            block_latencies.size();

        double squared_deviations = 0.0;

        for (double value : block_latencies)
        {
            const double difference = value - mean;
            squared_deviations += difference * difference;
        }

        const double standard_deviation =
            std::sqrt(squared_deviations / (block_latencies.size() - 1));

        const double median_latency = median(block_latencies);

        return {
            median_latency,
            mean,
            standard_deviation,
            batch_size * 1.0e6 / median_latency};
    }

    void write_result(
        std::ofstream &output,
        int round,
        int batch_size,
        const std::string &implementation,
        const TimingResult &result)
    {
        output
            << round << ','
            << batch_size << ','
            << implementation << ','
            << std::fixed << std::setprecision(6)
            << result.median_us << ','
            << result.mean_us << ','
            << result.stddev_us << ','
            << result.throughput << ','
            << kMeasurementBlocks << ','
            << kIterationsPerBlock << ','
            << kWarmupIterations << '\n';
    }

} // namespace

int main(int argc, char *argv[])
{
    try
    {
        using namespace lth;

        if (argc > 2)
        {
            std::cerr << "Usage: ./lth_i_sparse_benchmark [round]\n";
            return 1;
        }

        if (argc == 2)
        {
            try
            {
                std::size_t parsed_characters = 0;
                const std::string argument = argv[1];
                kRound = std::stoi(argument, &parsed_characters);

                if (parsed_characters != argument.size())
                {
                    throw std::invalid_argument("Trailing characters");
                }
            }
            catch (const std::exception &)
            {
                std::cerr << "Invalid pruning round. Enter an integer from 0 to 18.\n";
                return 1;
            }
        }

        if (kRound < 0 || kRound > 18)
        {
            std::cerr << "Round must be between 0 and 18.\n";
            return 1;
        }

        const std::string round_number =
            (kRound < 10 ? "0" : "") + std::to_string(kRound);
        const std::string round_directory =
            "results/imp_full/round_" + round_number;
        const std::string output_path =
            "results/analysis/inference/latency/raw/cpp/round_sweep/cpp_inference_round_" +
            round_number + ".csv";

        std::cout << "C++ dense vs CSR inference benchmark\n";
        std::cout << "Pruning round: " << kRound << '\n';
        std::cout << "Warmup iterations: " << kWarmupIterations << '\n';
        std::cout << "Measurement blocks: " << kMeasurementBlocks << '\n';
        std::cout << "Iterations per block: "
                  << kIterationsPerBlock << "\n\n";

        // Reconstruct the exact architecture before loading weights.
        ExperimentConfig config;

        Network network(config.seed);
        network.add(784, 300, Act::ReLU, Init::GlorotNormal);
        network.add(300, 100, Act::ReLU, Init::GlorotNormal);
        network.add(100, 10, Act::None, Init::GlorotNormal);

        network.load(round_directory + "/best_model.bin");

        const std::vector<std::size_t> layer_sizes = {
            784 * 300,
            300 * 100,
            100 * 10};

        IMPRoundResult round{};
        round.round = kRound;
        round.masks_per_layer = load_masks_csv(
            round_directory + "/masks.csv",
            layer_sizes);

        SparseNetwork sparse = make_sparse_network(network, round);

        // Create a dense reference with the same weights and mask.
        Network dense_reference = network;

        for (std::size_t layer = 0;
             layer < dense_reference.layers.size();
             ++layer)
        {
            const auto &mask = round.masks_per_layer[layer];

            for (std::size_t i = 0; i < mask.size(); ++i)
            {
                if (mask[i] == 0)
                {
                    dense_reference.layers[layer].W.data[i] = 0.0f;
                }
            }
        }

        // Dataset loading and batch preparation are outside the timed region.
        MNISTDataset dataset =
            load_mnist_dataset("../NNLib/data", config);

        const Matrix &test_images = dataset.test_images;

        if (test_images.rows != 10000 || test_images.cols != 784)
        {
            throw std::runtime_error(
                "Unexpected MNIST test dimensions");
        }

        const std::vector<int> batch_sizes = {1, 8, 32, 64, 256};

        std::vector<Matrix> batches;
        batches.reserve(batch_sizes.size());

        for (int batch_size : batch_sizes)
        {
            Matrix batch(batch_size, test_images.cols);

            for (int r = 0; r < batch_size; ++r)
            {
                for (int c = 0; c < test_images.cols; ++c)
                {
                    batch.data[r * batch.cols + c] =
                        test_images.data[r * test_images.cols + c];
                }
            }

            batches.push_back(std::move(batch));
        }

        std::filesystem::create_directories(
            "results/analysis/inference/latency/raw/cpp/round_sweep");

        std::ofstream csv(output_path);
        if (!csv)
        {
            throw std::runtime_error(
                "Could not create benchmark CSV: " + output_path);
        }

        csv << "round,batch_size,implementation,"
               "median_latency_us,mean_latency_us,"
               "stddev_latency_us,throughput_examples_per_sec,"
               "measurement_blocks,iterations_per_block,"
               "warmup_iterations\n";

        std::cout << std::left
                  << std::setw(12) << "Batch"
                  << std::setw(14) << "Implementation"
                  << std::right
                  << std::setw(16) << "Median (us)"
                  << std::setw(16) << "SD (us)"
                  << std::setw(20) << "Examples/sec"
                  << '\n';

        for (std::size_t i = 0; i < batch_sizes.size(); ++i)
        {
            const int batch_size = batch_sizes[i];
            const Matrix &batch = batches[i];

            auto dense_forward_call = [&]()
            {
                return dense_forward(dense_reference, batch);
            };

            auto sparse_forward_call = [&]()
            {
                return sparse.forward(batch);
            };

            // Warm up both implementations before measuring either.
            warmup(dense_forward_call);
            warmup(sparse_forward_call);

            std::vector<double> dense_timings;
            std::vector<double> sparse_timings;

            dense_timings.reserve(kMeasurementBlocks);
            sparse_timings.reserve(kMeasurementBlocks);

            // Alternate measurement order to reduce systematic timing bias.
            for (int block = 0; block < kMeasurementBlocks; ++block)
            {
                if (block % 2 == 0)
                {
                    dense_timings.push_back(
                        measure_block(dense_forward_call));
                    sparse_timings.push_back(
                        measure_block(sparse_forward_call));
                }
                else
                {
                    sparse_timings.push_back(
                        measure_block(sparse_forward_call));
                    dense_timings.push_back(
                        measure_block(dense_forward_call));
                }
            }

            const TimingResult dense_result =
                summarize_timings(dense_timings, batch_size);
            const TimingResult sparse_result =
                summarize_timings(sparse_timings, batch_size);

            write_result(
                csv, kRound, batch_size, "dense", dense_result);
            write_result(
                csv, kRound, batch_size, "csr", sparse_result);

            std::cout << std::left
                      << std::setw(12) << batch_size
                      << std::setw(14) << "Dense"
                      << std::right
                      << std::setw(16) << std::fixed
                      << std::setprecision(3)
                      << dense_result.median_us
                      << std::setw(16)
                      << dense_result.stddev_us
                      << std::setw(20)
                      << std::setprecision(1)
                      << dense_result.throughput
                      << '\n';

            std::cout << std::left
                      << std::setw(12) << ""
                      << std::setw(14) << "CSR"
                      << std::right
                      << std::setw(16) << std::fixed
                      << std::setprecision(3)
                      << sparse_result.median_us
                      << std::setw(16)
                      << sparse_result.stddev_us
                      << std::setw(20)
                      << std::setprecision(1)
                      << sparse_result.throughput
                      << "\n\n";
        }

        csv.close();
        if (!csv)
        {
            throw std::runtime_error(
                "Failed while writing benchmark CSV: " + output_path);
        }

        std::cout << "Benchmark complete.\n";
        std::cout << "CSV: " << output_path << '\n';
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Benchmark failed: "
                  << error.what() << '\n';
        return 1;
    }
}
