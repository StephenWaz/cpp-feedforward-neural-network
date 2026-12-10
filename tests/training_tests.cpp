#include "metrics.h"
#include "training.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using namespace ese327;

void verify(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool same(const NeuralNetwork::Parameters& left, const NeuralNetwork::Parameters& right) {
    return left.hidden_weights == right.hidden_weights && left.hidden_biases == right.hidden_biases &&
        left.output_weights == right.output_weights && left.output_biases == right.output_biases;
}

// Repeat the same seeded training and check the shuffle, row coverage, and number of updates each epoch.
void test_training() {
    const std::vector<LabeledExample> rows{{{0.0}, 0}, {{1.0}, 1}, {{2.0}, 0}, {{3.0}, 1}, {{4.0}, 1}};
    NeuralNetwork actual(1, 3, 2, 77), reference(1, 3, 2, 77), repeated(1, 3, 2, 77);
    Trainer first(2, 0.2, 91), second(2, 0.2, 91);
    std::vector<std::vector<std::size_t>> orders;
    for (std::size_t epoch = 0; epoch < 4; ++epoch) {
        verify(first.epoch(actual, rows) == 3 && second.epoch(repeated, rows) == 3, "wrong batch count");
        const auto& order = first.last_order();
        auto sorted = order;
        std::sort(sorted.begin(), sorted.end());
        verify(sorted == std::vector<std::size_t>{0, 1, 2, 3, 4}, "epoch dropped or repeated a row");
        verify(order == second.last_order() && same(actual.parameters(), repeated.parameters()), "trajectory changed on repeat");
        orders.push_back(order);

        // Replay the full batches and calculate the last singleton's update without dividing by two.
        reference.train_batch({rows[order[0]], rows[order[1]]}, 0.2);
        reference.train_batch({rows[order[2]], rows[order[3]]}, 0.2);
        const auto gradient = reference.gradients(rows[order[4]]);
        auto expected = reference.parameters();
        const auto update = [](auto& values, const auto& grads) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] -= 0.2 * grads[i];
            }
        };
        update(expected.hidden_weights, gradient.hidden_weights);
        update(expected.hidden_biases, gradient.hidden_biases);
        update(expected.output_weights, gradient.output_weights);
        update(expected.output_biases, gradient.output_biases);
        reference.set_parameters(expected);
        verify(same(actual.parameters(), expected), "final singleton used an incorrect gradient divisor");
    }
    verify(orders[0] != orders[1], "identical order across successive fixture epochs");
    // Check that evaluation and prediction leave the trained parameters as they were.
    const auto before = actual.parameters();
    verify(std::isfinite(evaluate(actual, rows).loss) && predict_all(actual, rows).size() == rows.size(),
           "invalid evaluation output");
    verify(same(actual.parameters(), before), "evaluation or prediction modified weights");

    auto invalid = rows;
    invalid[0].features[0] = std::numeric_limits<double>::infinity();
    bool rejected = false;
    try {
        first.epoch(actual, invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    verify(rejected, "non-finite row accepted");
    std::cout << "PASS four exact repeated trajectories, each epoch visits 5/5 rows with batches 2,2,1\n"
                 "PASS singleton gradient divisor, read-only evaluation and prediction, non-finite rejection\n";
}

// Verify confusion counts, accuracy, and one-vs-rest rates, including undefined ratios.
void test_metrics() {
    const auto report = classification_report({0, 1, 1, 1, 0}, {0, 0, 1, 2, 2}, 3);
    verify(report.confusion == std::vector<std::vector<std::size_t>>{{1, 1, 0}, {0, 1, 0}, {1, 1, 0}},
           "unexpected confusion matrix or total");
    verify(report.accuracy == 0.4 && report.per_class[0].recall == 0.5 &&
           report.per_class[0].specificity == 2.0 / 3.0 && report.per_class[0].precision == 0.5 &&
           report.per_class[2].recall == 0 && !report.per_class[2].precision, "incorrect one-vs-rest metrics");
    const auto one_class = classification_report({0}, {0}, 2);
    verify(!one_class.per_class[0].specificity && !one_class.per_class[1].recall &&
           !one_class.per_class[1].precision, "zero denominator was not undefined");
    bool rejected = false;
    try {
        classification_report({3}, {0}, 3);
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    verify(rejected, "invalid confusion-matrix index accepted");
    std::cout << "PASS confusion totals 5/5, accuracy 0.4, class-0 recall/specificity/precision 0.5/0.666667/0.5, undefined ratios\n";
}

}  // namespace

int main() {
    try {
        test_training();
        test_metrics();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return 0;
}
