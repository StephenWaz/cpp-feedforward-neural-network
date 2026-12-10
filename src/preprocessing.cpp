#include "preprocessing.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace ese327 {
namespace {

// Find the training median for imputation.
void fit_numeric(FittedFeature& feature, std::vector<double>& observed, std::size_t row_count) {
    feature.all_missing = observed.empty();
    std::sort(observed.begin(), observed.end());
    if (!observed.empty()) {
        const auto middle = observed.size() / 2;
        feature.median = observed.size() % 2 == 0
            ? 0.5 * observed[middle - 1] + 0.5 * observed[middle] : observed[middle];
    }
    const auto missing = row_count - observed.size();
    feature.zero_variance = observed.empty() || observed.front() == observed.back();
    // Leave the divisor at one for constant or entirely missing training columns.
    if (feature.zero_variance) {
        feature.mean = feature.median;
        return;
    }
    // Include the imputed training values in the mean and population standard deviation.
    const double sum = std::accumulate(observed.begin(), observed.end(), feature.median * missing);
    feature.mean = sum / static_cast<double>(row_count);
    const double missing_difference = feature.median - feature.mean;
    double squared_differences = missing_difference * missing_difference * missing;
    for (double value : observed) {
        const double difference = value - feature.mean;
        squared_differences += difference * difference;
    }
    const double deviation = std::sqrt(squared_differences / static_cast<double>(row_count));
    if (!std::isfinite(feature.mean) || !std::isfinite(deviation)) {
        throw std::overflow_error("non-finite training statistics for " + feature.source.name);
    }
    feature.zero_variance = deviation == 0.0;
    feature.divisor = feature.zero_variance ? 1.0 : deviation;
}

}  // namespace

std::size_t FittedFeature::width() const {
    return source.kind == FeatureKind::numeric ? 1 : categories.size() + 2;
}

// Use separate one-hot columns for missing values and categories unseen during fitting.
std::size_t FittedFeature::category_index(const std::string& value) const {
    if (value.empty()) {
        return categories.size();
    }
    const auto found = std::lower_bound(categories.begin(), categories.end(), value);
    if (found == categories.end() || *found != value) {
        return categories.size() + 1;
    }
    return static_cast<std::size_t>(found - categories.begin());
}

// Fit from training rows only so information from the test set cannot enter the model through encoding.
Preprocessor Preprocessor::fit(const RawDataset& dataset, const std::vector<std::size_t>& train) {
    if (train.empty() || dataset.features.empty()) {
        throw std::invalid_argument("fit requires training rows and feature definitions");
    }
    std::set<std::size_t> seen;
    std::set<std::string> labels;
    for (const auto row : train) {
        const auto& example = dataset.rows.at(row);
        if (!seen.insert(row).second || example.label.empty() || example.values.size() != dataset.features.size()) {
            throw std::invalid_argument("invalid training row");
        }
        labels.insert(example.label);
    }
    if (labels.size() < 2) {
        throw std::invalid_argument("fit requires at least two training classes");
    }

    Preprocessor result;
    // Sort class labels and carry the original feature order into the encoded columns.
    result.labels_.assign(labels.begin(), labels.end());
    for (std::size_t column = 0; column < dataset.features.size(); ++column) {
        FittedFeature feature{dataset.features[column], result.width_, {}};
        if (feature.source.kind == FeatureKind::numeric) {
            std::vector<double> observed;
            observed.reserve(train.size());
            for (const auto row : train) {
                const auto& value = dataset.rows[row].values[column];
                if (!value.empty()) {
                    observed.push_back(read_number(value));
                }
            }
            fit_numeric(feature, observed, train.size());
        } else {
            // Collect distinct nonmissing training categories in sorted order.
            std::set<std::string> categories;
            for (const auto row : train) {
                const auto& value = dataset.rows[row].values[column];
                if (!value.empty()) {
                    categories.insert(value);
                }
            }
            feature.all_missing = categories.empty();
            feature.categories.assign(categories.begin(), categories.end());
        }
        result.width_ += feature.width();
        result.features_.push_back(std::move(feature));
    }
    return result;
}

// Apply the saved encoding to one row, using the same rules for training and evaluation.
LabeledExample Preprocessor::transform(const RawRow& row) const {
    if (row.values.size() != features_.size()) {
        throw std::invalid_argument("raw feature count differs from the fitted schema");
    }
    // Use the label's position in the fitted list as its zero-based class index.
    const auto label = std::lower_bound(labels_.begin(), labels_.end(), row.label);
    if (label == labels_.end() || *label != row.label) {
        throw std::invalid_argument("class was absent during fit: " + row.label);
    }
    LabeledExample result{std::vector<double>(width_), static_cast<std::size_t>(label - labels_.begin())};
    for (std::size_t column = 0; column < features_.size(); ++column) {
        const auto& feature = features_[column];
        const auto& value = row.values[column];
        if (feature.source.kind == FeatureKind::numeric) {
            const double number = value.empty() ? feature.median : read_number(value);
            const double scaled = (number - feature.mean) / feature.divisor;
            if (!std::isfinite(scaled)) {
                throw std::overflow_error("non-finite transformed feature: " + feature.source.name);
            }
            result.features[feature.offset] = scaled;
        } else {
            // Turn on one column in this feature's one-hot block.
            result.features[feature.offset + feature.category_index(value)] = 1.0;
        }
    }
    return result;
}

}  // namespace ese327
