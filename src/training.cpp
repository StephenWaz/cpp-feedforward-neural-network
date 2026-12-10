#include "training.h"

#include "dataset.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace ese327 {
namespace {

std::vector<std::string> csv_fields(std::string line) {
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    std::vector<std::string> fields;
    std::size_t begin = 0;
    for (auto end = line.find(','); end != std::string::npos; end = line.find(',', begin)) {
        fields.push_back(line.substr(begin, end - begin));
        begin = end + 1;
    }
    fields.push_back(line.substr(begin));
    return fields;
}

}  // namespace

// Read an already encoded CSV with numbered feature columns and a final label column.
PreparedData load_prepared_csv(const std::filesystem::path& path, std::size_t expected_classes) {
    std::ifstream input(path, std::ios::binary);
    std::string line;
    if (!std::getline(input, line)) {
        throw std::invalid_argument("cannot read prepared CSV: " + path.string());
    }
    const auto header = csv_fields(line);
    if (header.size() < 2 || header.back() != "label") {
        throw std::invalid_argument("expected prepared feature columns followed by label");
    }
    PreparedData result{header.size() - 1, expected_classes, {}};
    for (std::size_t i = 0; i < result.width; ++i) {
        if (header[i] != "x" + std::to_string(i)) {
            throw std::invalid_argument("prepared feature columns are out of order");
        }
    }
    // Check each row's width while collecting the class indices it uses.
    std::set<std::size_t> labels;
    while (std::getline(input, line)) {
        const auto fields = csv_fields(line);
        if (fields.size() != header.size()) {
            throw std::invalid_argument("wrong prepared CSV row width at row " + std::to_string(result.rows.size() + 2));
        }
        LabeledExample row{{}, read_index(fields.back())};
        labels.insert(row.label);
        row.features.reserve(result.width);
        for (std::size_t i = 0; i < result.width; ++i) {
            row.features.push_back(read_number(fields[i]));
        }
        result.rows.push_back(std::move(row));
    }
    if (!input.eof() || result.rows.empty()) {
        throw std::invalid_argument("empty or unreadable prepared data");
    }
    // Infer contiguous classes on training data. Evaluation only needs labels in the training range.
    if (expected_classes == 0) {
        result.classes = labels.size();
        if (result.classes < 2 || *labels.rbegin() >= result.classes) {
            throw std::invalid_argument("training needs contiguous labels for at least two classes");
        }
    } else if (*labels.rbegin() >= expected_classes) {
        throw std::invalid_argument("evaluation contains an unknown class index");
    }
    return result;
}

Trainer::Trainer(std::size_t batch_size, double learning_rate, std::uint32_t shuffle_seed)
    : batch_size_(batch_size), learning_rate_(learning_rate), shuffle_(shuffle_seed) {
    if (batch_size == 0 || !std::isfinite(learning_rate) || learning_rate <= 0.0) {
        throw std::invalid_argument("positive batch size and finite positive learning rate required");
    }
}

std::size_t Trainer::epoch(NeuralNetwork& model, const std::vector<LabeledExample>& rows) {
    constexpr std::uint64_t range = std::uint64_t{1} << 32;
    if (rows.empty() || rows.size() > range) {
        throw std::invalid_argument("training row count outside supported shuffle range");
    }
    order_.resize(rows.size());
    std::iota(order_.begin(), order_.end(), std::size_t{0});
    // Shuffle row indices in place using Fisher-Yates and the trainer's seeded engine.
    for (std::size_t remaining = order_.size(); remaining > 1; --remaining) {
        const auto limit = range - range % remaining;
        auto draw = shuffle_();
        // Reject the extra draws before taking a remainder so each position is equally likely.
        while (draw >= limit) {
            draw = shuffle_();
        }
        std::swap(order_[remaining - 1], order_[draw % remaining]);
    }
    std::size_t updates = 0;
    batch_.reserve(std::min(batch_size_, rows.size()));
    // Visit the shuffled rows once. The final batch may have fewer examples.
    for (std::size_t start = 0; start < rows.size();) {
        batch_.clear();
        const auto end = start + std::min(batch_size_, rows.size() - start);
        for (; start < end; ++start) {
            batch_.push_back(rows[order_[start]]);
        }
        model.train_batch(batch_, learning_rate_);
        // Each completed batch contributes one gradient update.
        ++updates;
    }
    return updates;
}

// Use the output scores to compute accuracy, mean half squared-error and hidden saturation.
Evaluation evaluate(const NeuralNetwork& model, const std::vector<LabeledExample>& rows) {
    if (rows.empty()) {
        throw std::invalid_argument("evaluation needs at least one row");
    }
    Evaluation result;
    std::size_t correct = 0, saturated = 0, hidden_count = 0;
    for (const auto& row : rows) {
        const auto activation = model.forward(row.features);
        const auto maximum = std::max_element(activation.output.begin(), activation.output.end());
        correct += static_cast<std::size_t>(maximum - activation.output.begin()) == row.label;
        result.loss += model.loss(row);
        hidden_count += activation.hidden.size();
        saturated += static_cast<std::size_t>(std::count_if(activation.hidden.begin(), activation.hidden.end(),
            [](double value) { return value < 0.01 || value > 0.99; }));
    }
    result.loss /= rows.size();
    result.accuracy = static_cast<double>(correct) / rows.size();
    result.saturated_hidden_fraction = static_cast<double>(saturated) / hidden_count;
    return result;
}

// Generate class predictions in input order without changing the model.
std::vector<std::size_t> predict_all(const NeuralNetwork& model, const std::vector<LabeledExample>& rows) {
    std::vector<std::size_t> result;
    result.reserve(rows.size());
    for (const auto& row : rows) {
        result.push_back(model.predict(row.features));
    }
    return result;
}

}  // namespace ese327
