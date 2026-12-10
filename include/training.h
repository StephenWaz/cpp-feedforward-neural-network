#pragma once

#include "neural_network.h"

#include <filesystem>
#include <random>

namespace ese327 {

// Encoded features, the training class count, and rows in file order.
struct PreparedData {
    std::size_t width;
    std::size_t classes;
    std::vector<LabeledExample> rows;
};

// Supply the training class count when loading evaluation rows.
PreparedData load_prepared_csv(const std::filesystem::path& path, std::size_t expected_classes = 0);

// Keep the shuffle state across epochs and apply mini-batch updates.
class Trainer {
public:
    Trainer(std::size_t batch_size, double learning_rate, std::uint32_t shuffle_seed);
    // Visit each row once and return the number of parameter updates.
    std::size_t epoch(NeuralNetwork& model, const std::vector<LabeledExample>& rows);
    // Expose the most recent shuffle so a test can check row coverage.
    const std::vector<std::size_t>& last_order() const noexcept { return order_; }

private:
    std::size_t batch_size_;
    double learning_rate_;
    std::mt19937 shuffle_;
    std::vector<std::size_t> order_;
    std::vector<LabeledExample> batch_;
};

// Mean loss, classification accuracy, and the fraction of hidden activations near a sigmoid endpoint.
struct Evaluation {
    double loss = 0.0;
    double accuracy = 0.0;
    double saturated_hidden_fraction = 0.0;
};

// Evaluate the given rows without changing the parameters.
Evaluation evaluate(const NeuralNetwork& model, const std::vector<LabeledExample>& rows);
// Return one class index per row in the same order.
std::vector<std::size_t> predict_all(const NeuralNetwork& model, const std::vector<LabeledExample>& rows);

}  // namespace ese327
