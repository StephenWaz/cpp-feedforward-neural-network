#include "metrics.h"
#include "neural_network.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ese327::classification_accuracy;
using ese327::LabeledExample;
using ese327::NeuralNetwork;
using Parameters = NeuralNetwork::Parameters;

struct ParameterBlock {
    const char* name;
    std::vector<double> Parameters::* values;
};

constexpr std::array<ParameterBlock, 4> blocks{{
    {"W_h", &Parameters::hidden_weights}, {"b_h", &Parameters::hidden_biases},
    {"W_o", &Parameters::output_weights}, {"b_o", &Parameters::output_biases},
}};

const Parameters fixture_weights{{0.4, -0.2, -0.3, 0.1}, {0.1, -0.15},
                                 {0.2, -0.4, -0.7, 0.3, 0.6, 0.5}, {0.05, -0.1, 0.2}};
const LabeledExample fixture_example{{0.5, -1.0}, 1};
constexpr double reference_tolerance = 1e-12;

// Reference values came from evaluating the scalar forward equations with
// 65-digit Decimal arithmetic and differencing the loss with a 1e-23 step.
const Parameters reference_gradients{
    {0.025247083859689054, -0.050494167719378108, -0.0023685745489640907, 0.0047371490979281814},
    {0.050494167719378108, -0.0047371490979281814},
    {0.078346951999784476, 0.050511892189619791, -0.089807982605824952,
     -0.057901054468145212, 0.092016663100970353, 0.059325036233924786},
    {0.12586678048268778, -0.14427927754319667, 0.14782759047615703},
};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const std::string& message) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << std::setprecision(17) << "expected " << expected << ", observed " << actual << '\n';
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Call>
void require_throws(Call call, const std::string& message) {
    try {
        call();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

bool identical(const Parameters& left, const Parameters& right) {
    return std::all_of(blocks.begin(), blocks.end(), [&](const ParameterBlock& block) {
        return left.*block.values == right.*block.values;
    });
}

// Load the fixed weights and biases used in the report's worked example.
NeuralNetwork fixture() {
    NeuralNetwork model(2, 2, 3, 327);
    model.set_parameters(fixture_weights);
    return model;
}

// Compare both layers' activations and the loss with reference values.
void test_forward_and_loss() {
    const auto model = fixture();
    const auto result = model.forward(fixture_example.features);
    const std::vector<double> hidden{0.62245933120185456, 0.40131233988754800};
    const std::vector<double> output{0.50349167580992639, 0.39763529818405278, 0.68441399978849973};
    require(result.hidden.size() == hidden.size() && result.output.size() == output.size(),
            "incorrect activation sizes");
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        near(result.hidden[i], hidden[i], reference_tolerance, "hidden activation mismatch");
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        near(result.output[i], output[i], reference_tolerance, "output activation mismatch");
    }
    const double loss = model.loss(fixture_example);
    near(loss, 0.54238481235509777, reference_tolerance, "loss mismatch");
    std::cout << std::setprecision(16) << "  hidden=" << result.hidden[0] << ',' << result.hidden[1]
              << " output=" << result.output[0] << ',' << result.output[1] << ',' << result.output[2]
              << " loss=" << loss << '\n';
}

// Compare analytical gradients and a parameter update with the numerical reference.
void test_backprop_and_update() {
    auto model = fixture();
    constexpr double learning_rate = 0.3;
    const auto gradients = model.gradients(fixture_example);
    model.train_batch({fixture_example}, learning_rate);

    double maximum_gradient_difference = 0.0;
    double maximum_update_difference = 0.0;
    for (const auto& block : blocks) {
        const auto& initial = fixture_weights.*block.values;
        const auto& expected = reference_gradients.*block.values;
        for (std::size_t i = 0; i < initial.size(); ++i) {
            const double actual = (gradients.*block.values)[i];
            const double updated = (model.parameters().*block.values)[i];
            const double expected_update = initial[i] - learning_rate * expected[i];
            near(actual, expected[i], reference_tolerance, "one-step gradient mismatch");
            near(updated, expected_update, reference_tolerance, "one-step parameter mismatch");
            maximum_gradient_difference = std::max(maximum_gradient_difference, std::abs(actual - expected[i]));
            maximum_update_difference = std::max(maximum_update_difference, std::abs(updated - expected_update));
        }
    }

    const LabeledExample second{{-0.3, 0.2}, 2};
    model.set_parameters(fixture_weights);
    // Use a second example to check that a batch step uses the mean of the two gradients.
    const auto second_gradients = model.gradients(second);
    model.train_batch({fixture_example, second}, learning_rate);
    for (const auto& block : blocks) {
        const auto& initial = fixture_weights.*block.values;
        const auto& first = gradients.*block.values;
        const auto& last = second_gradients.*block.values;
        for (std::size_t i = 0; i < initial.size(); ++i) {
            const double expected = initial[i] - learning_rate * (first[i] + last[i]) / 2.0;
            near((model.parameters().*block.values)[i], expected, reference_tolerance, "batch mean mismatch");
        }
    }
    std::cout << "  max_reference_gradient_difference=" << maximum_gradient_difference
              << " max_reference_update_difference=" << maximum_update_difference << '\n';
}

// Perturb each parameter in both directions to estimate its gradient from the resulting losses.
void test_gradient_check() {
    auto model = fixture();
    const auto analytical = model.gradients(fixture_example);
    constexpr double epsilon = 1e-5;
    constexpr double absolute_tolerance = 1e-9;
    constexpr double relative_tolerance = 1e-6;
    double worst_absolute = 0.0;
    double worst_relative = 0.0;
    std::size_t failed = 0;

    std::cout << "  parameter analytical numerical absolute_error relative_error result\n";
    for (const auto& block : blocks) {
        const auto& expected = analytical.*block.values;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            auto parameters = fixture_weights;
            auto& value = (parameters.*block.values)[i];
            const double initial = value;
            value = initial + epsilon;
            model.set_parameters(parameters);
            const double plus = model.loss(fixture_example);
            value = initial - epsilon;
            model.set_parameters(parameters);
            const double minus = model.loss(fixture_example);
            const double numerical = (plus - minus) / (2.0 * epsilon);

            const double error = std::abs(expected[i] - numerical);
            const double scale = std::max(std::abs(expected[i]), std::abs(numerical));
            const double relative = scale == 0.0 ? 0.0 : error / scale;
            const bool passed = error <= absolute_tolerance + relative_tolerance * scale;
            failed += !passed;
            worst_absolute = std::max(worst_absolute, error);
            worst_relative = std::max(worst_relative, relative);
            std::cout << "  " << block.name << '[' << i << "] " << expected[i] << ' ' << numerical
                      << ' ' << error << ' ' << relative << ' ' << (passed ? "PASS" : "FAIL") << '\n';
        }
    }
    std::cout << "  worst_absolute_error=" << worst_absolute << " worst_relative_error=" << worst_relative << '\n';
    require(failed == 0, "finite-difference tolerance exceeded");
}

// Check reproducible initialization from the same seed and variation with a different seed.
void test_seed() {
    const NeuralNetwork first(3, 4, 2, 327);
    const NeuralNetwork repeat(3, 4, 2, 327);
    const NeuralNetwork other(3, 4, 2, 328);
    require(identical(first.parameters(), repeat.parameters()), "same seed changed parameters");
    require(!identical(first.parameters(), other.parameters()), "different seed did not change parameters");
    require(first.forward({0.1, 0.2, 0.3}).output == repeat.forward({0.1, 0.2, 0.3}).output,
            "same seed changed scores");
    require(first.parameters().hidden_biases == std::vector<double>(4) &&
            first.parameters().output_biases == std::vector<double>(2), "initial biases must be zero");
}

// Check multiclass predictions and accuracy against known labels.
void test_predictions_and_accuracy() {
    NeuralNetwork model(1, 2, 3, 327);
    model.set_parameters({{12.0, 12.0}, {6.0, -6.0}, {-4.0, 0.0, 4.0, -4.0, 0.0, 4.0}, {2.0, -2.0, -2.0}});
    std::vector<std::size_t> predictions;
    for (const double input : {-1.0, 0.0, 1.0}) {
        const auto result = model.forward({input});
        require(result.hidden.size() == 2 && result.output.size() == 3, "incorrect prediction shape");
        for (const double score : result.output) {
            require(score >= 0.0 && score <= 1.0, "score outside sigmoid range");
        }
        const auto label = model.predict({input});
        require(label < result.output.size(), "predicted class outside valid range");
        predictions.push_back(label);
    }
    require(predictions == std::vector<std::size_t>{0, 1, 2}, "three-class mapping mismatch");
    near(classification_accuracy(predictions, {0, 1, 2}), 1.0, 0.0, "perfect accuracy mismatch");
    near(classification_accuracy(predictions, {0, 0, 2}), 2.0 / 3.0, 0.0, "partial accuracy mismatch");
    model.set_parameters({{0.0, 0.0}, {0.0, 0.0}, std::vector<double>(6), std::vector<double>(3)});
    require(model.predict({0.0}) == 0, "class tie must select lowest index");
}

// Check invalid inputs and numerical edge cases.
void test_input_and_numerical_safety() {
    auto model = fixture();
    const double infinity = std::numeric_limits<double>::infinity();
    require_throws<std::invalid_argument>([] { NeuralNetwork invalid(1, 0, 2, 327); }, "zero hidden width accepted");
    require_throws<std::invalid_argument>([&] { model.forward({0.0}); }, "wrong feature count accepted");
    require_throws<std::invalid_argument>([&] { model.forward({0.0, infinity}); }, "non-finite feature accepted");
    require_throws<std::out_of_range>([&] { model.loss({{0.0, 0.0}, 3}); }, "out-of-range label accepted");
    require_throws<std::invalid_argument>([&] { model.set_parameters({}); }, "wrong parameter shape accepted");
    auto invalid = fixture_weights;
    invalid.hidden_biases[0] = infinity;
    require_throws<std::invalid_argument>([&] { model.set_parameters(invalid); }, "non-finite parameter accepted");
    require_throws<std::invalid_argument>([&] { model.train_batch({}, 0.3); }, "empty batch accepted");
    require_throws<std::invalid_argument>([&] { model.train_batch({fixture_example}, 0.0); }, "zero learning rate accepted");
    require_throws<std::invalid_argument>([&] { model.train_batch({fixture_example}, infinity); }, "infinite learning rate accepted");
    require_throws<std::out_of_range>([&] { model.train_batch({fixture_example, {{0.0, 0.0}, 3}}, 0.3); },
                                      "out-of-range batch label accepted");
    require(identical(model.parameters(), fixture_weights), "invalid call changed parameters");
    require_throws<std::invalid_argument>([] { classification_accuracy({}, {}); }, "empty accuracy accepted");
    require_throws<std::invalid_argument>([] { classification_accuracy({0}, {0, 1}); }, "mismatched accuracy accepted");

    NeuralNetwork extreme(1, 1, 2, 327);
    extreme.set_parameters({{1000.0}, {0.0}, {0.0, 0.0}, {-1000.0, 1000.0}});
    const auto result = extreme.forward({1.0});
    require(result.hidden[0] == 1.0 && result.output == std::vector<double>{0.0, 1.0}, "unstable sigmoid");
    near(extreme.loss({{1.0}, 0}), 1.0, 0.0, "extreme-score loss mismatch");
    const double maximum = std::numeric_limits<double>::max();
    require_throws<std::overflow_error>([&] { extreme.forward({maximum}); }, "overflowing preactivation accepted");
    const Parameters large{{0.0}, {0.0}, {32.0, -32.0}, {-16.0, 16.0}};
    extreme.set_parameters(large);
    require_throws<std::overflow_error>([&] { extreme.gradients({{maximum}, 1}); }, "overflowing gradient accepted");
    require_throws<std::overflow_error>([&] { extreme.train_batch({{{2.0}, 1}}, maximum); }, "overflowing update accepted");
    require(identical(extreme.parameters(), large), "overflowing update changed parameters");
}

// Check that training reduces the XOR loss and learns all four labels.
void test_xor_learning() {
    constexpr std::uint32_t seed = 327;
    constexpr int epochs = 4000;
    constexpr double learning_rate = 2.0;
    const std::vector<LabeledExample> data{{{0, 0}, 0}, {{0, 1}, 1}, {{1, 0}, 1}, {{1, 1}, 0}};
    const std::vector<std::size_t> labels{0, 1, 1, 0};
    NeuralNetwork model(2, 4, 2, seed);
    const auto evaluate = [&] {
        double sum_loss = 0.0;
        std::vector<std::size_t> predictions;
        for (const auto& example : data) {
            sum_loss += model.loss(example);
            predictions.push_back(model.predict(example.features));
        }
        return std::array<double, 2>{sum_loss / static_cast<double>(data.size()),
                                    classification_accuracy(predictions, labels)};
    };

    const auto initial = evaluate();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        model.train_batch(data, learning_rate);
    }
    const auto final = evaluate();
    std::cout << std::setprecision(16) << "  seed=" << seed << " epochs=" << epochs
              << " learning_rate=" << learning_rate << " initial_loss=" << initial[0]
              << " final_loss=" << final[0] << " initial_accuracy=" << initial[1]
              << " final_accuracy=" << final[1] << '\n';
    require(final[0] < initial[0] && final[0] < 0.01, "XOR loss did not converge below 0.01");
    require(final[1] > initial[1] && final[1] == 1.0, "XOR accuracy did not improve to 4/4");
}

bool run(const char* name, void (*test)()) {
    try {
        test();
        std::cout << "PASS " << name << '\n';
        return true;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << name << ": " << error.what() << '\n';
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string suite = argc == 2 ? argv[1] : "";
    if (suite == "math") {
        bool passed = true;
        passed &= run("deterministic forward and loss", test_forward_and_loss);
        passed &= run("one-step gradients and batch updates", test_backprop_and_update);
        passed &= run("finite-difference gradients", test_gradient_check);
        passed &= run("deterministic initialization", test_seed);
        passed &= run("multiclass predictions and accuracy", test_predictions_and_accuracy);
        passed &= run("input and numerical safety", test_input_and_numerical_safety);
        return passed ? 0 : 1;
    }
    if (suite == "xor") {
        return run("XOR learning", test_xor_learning) ? 0 : 1;
    }
    std::cerr << "Usage: neural_network_tests math|xor\n";
    return 2;
}
