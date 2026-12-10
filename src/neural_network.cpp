#include "neural_network.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace ese327 {
namespace {

bool all_finite(const std::vector<double>& values) {
    return std::all_of(values.begin(), values.end(),
                       [](double value) { return std::isfinite(value); });
}

double sigmoid(double score) {
    if (!std::isfinite(score)) {
        throw std::overflow_error("non-finite preactivation");
    }
    // Take exp of a nonpositive input to avoid overflow in sigmoid.
    const double exponential = std::exp(-std::abs(score));
    const double denominator = 1.0 + exponential;
    return score >= 0.0 ? 1.0 / denominator : exponential / denominator;
}

std::vector<double> activate_layer(const std::vector<double>& input,
                                   const std::vector<double>& weights,
                                   const std::vector<double>& biases) {
    // Start each weighted sum with the receiving neuron's bias.
    std::vector<double> activations(biases.size());
    for (std::size_t unit = 0; unit < biases.size(); ++unit) {
        double score = biases[unit];
        for (std::size_t source = 0; source < input.size(); ++source) {
            // Each receiving neuron owns a contiguous row in the flat weight array.
            score += weights[unit * input.size() + source] * input[source];
        }
        activations[unit] = sigmoid(score);
    }
    return activations;
}

void initialize_weights(std::vector<double>& weights, std::size_t fan_in,
                        std::size_t fan_out, std::mt19937& engine) {
    // Set the initial range from the number of inputs and outputs in this layer.
    const double limit = std::sqrt(6.0 / (static_cast<double>(fan_in) + fan_out));
    // Map one draw per weight from the seeded engine into this range.
    constexpr double engine_range = 4294967296.0;
    for (double& weight : weights) {
        const double uniform = static_cast<double>(engine()) / engine_range;
        weight = limit * (2.0 * uniform - 1.0);
    }
}

void update_block(std::vector<double>& parameters, const std::vector<double>& totals,
                  double batch_size, double learning_rate) {
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        // Average over the actual batch size, then scale the step by the learning rate.
        const double mean_gradient = totals[i] / batch_size;
        parameters[i] -= learning_rate * mean_gradient;
        if (!std::isfinite(parameters[i])) {
            throw std::overflow_error("non-finite parameter update");
        }
    }
}

}  // namespace

NeuralNetwork::NeuralNetwork(std::size_t input_size, std::size_t hidden_size,
                             std::size_t class_count, std::uint32_t seed)
    : input_size_(input_size), hidden_size_(hidden_size), class_count_(class_count) {
    // Use one input per encoded feature and one output per class, with a single hidden layer.
    if (input_size == 0 || hidden_size == 0 || class_count < 2) {
        throw std::invalid_argument("network needs inputs, hidden units, and at least two classes");
    }
    const auto maximum = std::numeric_limits<std::size_t>::max();
    if (hidden_size > maximum / input_size || class_count > maximum / hidden_size) {
        throw std::length_error("weight matrix size overflows");
    }
    // Start biases at zero and use one seeded stream for both weight matrices.
    parameters_ = zero_parameters();
    std::mt19937 engine(seed);
    initialize_weights(parameters_.hidden_weights, input_size_, hidden_size_, engine);
    initialize_weights(parameters_.output_weights, hidden_size_, class_count_, engine);
}

NeuralNetwork::Parameters NeuralNetwork::zero_parameters() const {
    return {std::vector<double>(hidden_size_ * input_size_), std::vector<double>(hidden_size_),
            std::vector<double>(class_count_ * hidden_size_), std::vector<double>(class_count_)};
}

void NeuralNetwork::set_parameters(Parameters parameters) {
    if (parameters.hidden_weights.size() != hidden_size_ * input_size_ ||
        parameters.hidden_biases.size() != hidden_size_ ||
        parameters.output_weights.size() != class_count_ * hidden_size_ ||
        parameters.output_biases.size() != class_count_ ||
        !all_finite(parameters.hidden_weights) || !all_finite(parameters.hidden_biases) ||
        !all_finite(parameters.output_weights) || !all_finite(parameters.output_biases)) {
        throw std::invalid_argument("parameter blocks must match network dimensions and be finite");
    }
    parameters_ = std::move(parameters);
}

NeuralNetwork::ForwardResult NeuralNetwork::forward(const std::vector<double>& features) const {
    if (features.size() != input_size_ || !all_finite(features)) {
        throw std::invalid_argument("features must match the input size and be finite");
    }
    // Pass the inputs through the hidden layer.
    auto hidden = activate_layer(features, parameters_.hidden_weights, parameters_.hidden_biases);
    // Use the hidden activations to calculate the output scores.
    auto output = activate_layer(hidden, parameters_.output_weights, parameters_.output_biases);
    return {std::move(hidden), std::move(output)};
}

void NeuralNetwork::validate_label(std::size_t label) const {
    if (label >= class_count_) {
        throw std::out_of_range("class label is outside the network's output range");
    }
}

double NeuralNetwork::loss(const LabeledExample& example) const {
    validate_label(example.label);
    const auto result = forward(example.features);
    // The one-hot target is 1 for the correct class and 0 for the rest.
    double squared_error = 0.0;
    for (std::size_t k = 0; k < class_count_; ++k) {
        const double error = result.output[k] - (k == example.label ? 1.0 : 0.0);
        squared_error += error * error;
    }
    // Each term is finite and at most one because the scores are sigmoid outputs.
    // Use half squared-error so differentiating the squared term cancels the factor of two.
    return 0.5 * squared_error;
}

void NeuralNetwork::accumulate_gradients(const LabeledExample& example, Parameters& totals) const {
    validate_label(example.label);
    const auto result = forward(example.features);
    std::vector<double> output_deltas(class_count_);
    for (std::size_t k = 0; k < class_count_; ++k) {
        const double score = result.output[k];
        const double error = score - (k == example.label ? 1.0 : 0.0);
        // Multiply the score-minus-target error by the sigmoid derivative.
        const double delta = error * score * (1.0 - score);
        output_deltas[k] = delta;
        // The bias gradient is the delta. Each weight gradient also includes its input activation.
        totals.output_biases[k] += delta;
        for (std::size_t j = 0; j < hidden_size_; ++j) {
            totals.output_weights[k * hidden_size_ + j] += delta * result.hidden[j];
        }
    }

    for (std::size_t j = 0; j < hidden_size_; ++j) {
        // Trace the output deltas back through the weights connected to this hidden neuron.
        double upstream = 0.0;
        for (std::size_t k = 0; k < class_count_; ++k) {
            upstream += parameters_.output_weights[k * hidden_size_ + j] * output_deltas[k];
        }
        const double activation = result.hidden[j];
        // Multiply by the hidden neuron's sigmoid derivative to finish the backward step.
        const double delta = upstream * (activation * (1.0 - activation));
        totals.hidden_biases[j] += delta;
        for (std::size_t i = 0; i < input_size_; ++i) {
            totals.hidden_weights[j * input_size_ + i] += delta * example.features[i];
        }
    }

    if (!all_finite(totals.hidden_weights) || !all_finite(totals.hidden_biases) ||
        !all_finite(totals.output_weights) || !all_finite(totals.output_biases)) {
        throw std::overflow_error("non-finite gradient");
    }
}

NeuralNetwork::Parameters NeuralNetwork::gradients(const LabeledExample& example) const {
    auto result = zero_parameters();
    accumulate_gradients(example, result);
    return result;
}

void NeuralNetwork::train_batch(const std::vector<LabeledExample>& batch, double learning_rate) {
    if (batch.empty() || !std::isfinite(learning_rate) || learning_rate <= 0.0) {
        throw std::invalid_argument("training needs a nonempty batch and a finite positive learning rate");
    }
    auto totals = zero_parameters();
    // Add each example's gradients at the same parameter values before applying the batch update.
    for (const auto& example : batch) {
        accumulate_gradients(example, totals);
    }

    // Commit only after all blocks have been checked.
    auto updated = parameters_;
    const double batch_size = static_cast<double>(batch.size());
    update_block(updated.hidden_weights, totals.hidden_weights, batch_size, learning_rate);
    update_block(updated.hidden_biases, totals.hidden_biases, batch_size, learning_rate);
    update_block(updated.output_weights, totals.output_weights, batch_size, learning_rate);
    update_block(updated.output_biases, totals.output_biases, batch_size, learning_rate);
    parameters_ = std::move(updated);
}

// Use the class with the highest output score. A tie keeps the first class.
std::size_t NeuralNetwork::predict(const std::vector<double>& features) const {
    const auto result = forward(features);
    return static_cast<std::size_t>(std::max_element(result.output.begin(), result.output.end()) -
                                    result.output.begin());
}

}  // namespace ese327
