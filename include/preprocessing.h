#pragma once

#include "dataset.h"
#include "neural_network.h"

namespace ese327 {

// The encoding for one raw feature, including its starting column.
struct FittedFeature {
    RawFeature source;
    std::size_t offset;
    // Known categories are sorted. The missing and unseen columns come after them.
    std::vector<std::string> categories;
    double median = 0.0;
    double mean = 0.0;
    double divisor = 1.0;
    bool zero_variance = false;
    bool all_missing = false;

    std::size_t width() const;
    std::size_t category_index(const std::string& value) const;
};

// Fit column and label mappings on training rows, then reuse them for each partition.
class Preprocessor {
public:
    static Preprocessor fit(const RawDataset& dataset, const std::vector<std::size_t>& train);
    // Apply the stored rules without updating the fitted statistics.
    LabeledExample transform(const RawRow& row) const;

    std::size_t width() const noexcept { return width_; }
    const std::vector<FittedFeature>& features() const noexcept { return features_; }
    const std::vector<std::string>& labels() const noexcept { return labels_; }

private:
    Preprocessor() = default;

    std::vector<FittedFeature> features_;
    std::vector<std::string> labels_;
    std::size_t width_ = 0;
};

}  // namespace ese327
