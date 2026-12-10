#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace ese327 {

double classification_accuracy(const std::vector<std::size_t>& predictions,
                               const std::vector<std::size_t>& labels);

// One-vs-rest rates for a class. An empty value means there was no denominator.
struct ClassMetrics {
    std::optional<double> recall;
    std::optional<double> specificity;
    std::optional<double> precision;
};

// Overall accuracy, the confusion matrix, and per-class rates.
struct ClassificationReport {
    double accuracy;
    std::vector<std::vector<std::size_t>> confusion;  // Actual rows, predicted columns.
    std::vector<ClassMetrics> per_class;
};

// Compare one predicted class index with one actual label per observation.
ClassificationReport classification_report(const std::vector<std::size_t>& predictions,
                                           const std::vector<std::size_t>& labels, std::size_t classes);

}  // namespace ese327
