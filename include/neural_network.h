#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ese327 {

// A prepared numeric input with its zero-based class index.
struct LabeledExample {
    std::vector<double> features;
    std::size_t label;
};

// A fully connected classifier with one sigmoid hidden layer and sigmoid output units.
class NeuralNetwork {
public:
    // These four blocks hold the weights and biases and also describe the shape of their gradients.
    struct Parameters {
        // Weight matrices are row-major, with one row per receiving unit.
        std::vector<double> hidden_weights;
        std::vector<double> hidden_biases;
        std::vector<double> output_weights;
        std::vector<double> output_biases;
    };

    // Keep both layers' activations for loss calculations and backpropagation.
    struct ForwardResult {
        std::vector<double> hidden;
        std::vector<double> output;
    };

    NeuralNetwork(std::size_t input_size, std::size_t hidden_size,
                  std::size_t class_count, std::uint32_t seed);

    // Inspect the model state or load known weights for the numerical tests.
    const Parameters& parameters() const noexcept { return parameters_; }
    void set_parameters(Parameters parameters);

    ForwardResult forward(const std::vector<double>& features) const;
    double loss(const LabeledExample& example) const;
    // Return the four gradient blocks for one example without updating the model.
    Parameters gradients(const LabeledExample& example) const;
    // Apply one gradient step using the average over the supplied batch.
    void train_batch(const std::vector<LabeledExample>& batch, double learning_rate);
    std::size_t predict(const std::vector<double>& features) const;

private:
    Parameters zero_parameters() const;
    void accumulate_gradients(const LabeledExample& example, Parameters& totals) const;
    void validate_label(std::size_t label) const;

    std::size_t input_size_;
    std::size_t hidden_size_;
    std::size_t class_count_;
    Parameters parameters_;
};

}  // namespace ese327
