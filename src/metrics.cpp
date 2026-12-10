#include "metrics.h"

#include <stdexcept>

namespace ese327 {

// Accuracy is the fraction of observations with matching predicted and actual labels.
double classification_accuracy(const std::vector<std::size_t>& predictions,
                               const std::vector<std::size_t>& labels) {
    if (labels.empty() || predictions.size() != labels.size()) {
        throw std::invalid_argument("accuracy needs equal-length, nonempty predictions and labels");
    }
    std::size_t correct = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        correct += predictions[i] == labels[i];
    }
    return static_cast<double>(correct) / static_cast<double>(labels.size());
}

ClassificationReport classification_report(const std::vector<std::size_t>& predictions,
                                           const std::vector<std::size_t>& labels, std::size_t classes) {
    if (classes < 2) {
        throw std::invalid_argument("a classification report requires at least two classes");
    }
    ClassificationReport report{classification_accuracy(predictions, labels),
                                std::vector<std::vector<std::size_t>>(classes, std::vector<std::size_t>(classes)), {}};
    // Fill the confusion matrix with actual classes as rows and predicted classes as columns.
    std::vector<std::size_t> actual(classes), predicted(classes);
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] >= classes || predictions[i] >= classes) {
            throw std::out_of_range("class index in metric input exceeds the class count");
        }
        ++report.confusion[labels[i]][predictions[i]];
        ++actual[labels[i]];
        ++predicted[predictions[i]];
    }
    // Leave the metric undefined if its denominator is zero.
    const auto ratio = [](std::size_t numerator, std::size_t denominator) -> std::optional<double> {
        if (denominator == 0) {
            return std::nullopt;
        }
        return static_cast<double>(numerator) / static_cast<double>(denominator);
    };
    // Treat this class as positive and all other classes as negative.
    for (std::size_t k = 0; k < classes; ++k) {
        const auto tp = report.confusion[k][k];
        // Subtract false positives from actual negatives to get true negatives. Actual positives include false negatives.
        const auto negatives = labels.size() - actual[k];
        const auto tn = negatives - (predicted[k] - tp);
        // Sensitivity uses actual positives, specificity uses actual negatives, and precision uses predicted positives.
        report.per_class.push_back({ratio(tp, actual[k]), ratio(tn, negatives), ratio(tp, predicted[k])});
    }
    return report;
}

}  // namespace ese327
