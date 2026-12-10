#include "preprocessing.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

using namespace ese327;

void verify(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Check that missing and unseen categories use different columns and that fitting uses training rows only.
void verify_leakage() {
    RawDataset fixture;
    fixture.features = {{"color", FeatureKind::categorical}, {"measurement", FeatureKind::numeric},
                        {"constant", FeatureKind::numeric}, {"all_missing", FeatureKind::numeric}};
    fixture.rows = {{1, "Y", {"B", "2", "7", ""}}, {2, "X", {"A", "4", "7", ""}},
                    {3, "X", {"", "", "7", ""}}, {4, "Y", {"C", "1000000", "7", "5"}}};
    const std::vector<std::size_t> train{0, 1, 2};
    const auto before = Preprocessor::fit(fixture, train);
    const auto test = before.transform(fixture.rows[3]);
    verify(before.labels() == std::vector<std::string>{"X", "Y"}, "label order incorrect");
    verify(before.features()[0].categories == std::vector<std::string>{"A", "B"}, "test-only category affected fit");
    verify(before.width() == 7 && test.label == 1 &&
           std::vector<double>(test.features.begin(), test.features.begin() + 4) == std::vector<double>{0, 0, 0, 1},
           "test-only category did not encode to UNKNOWN");
    verify(before.transform(fixture.rows[2]).features[2] == 1, "missing category did not encode to MISSING");

    // Change the category and the extreme numeric value on the test row. Neither should affect the fit.
    fixture.rows[3].values[0] = "D";
    fixture.rows[3].values[1] = "-1000000000000";
    const auto after = Preprocessor::fit(fixture, train);
    const auto& initial = before.features()[1];
    const auto& changed = after.features()[1];
    verify(before.features()[0].categories == after.features()[0].categories, "test category changed column order");
    verify(initial.median == 3 && initial.mean == 3 && std::abs(initial.divisor - std::sqrt(2.0 / 3.0)) < 1e-14,
           "training median or population statistics are incorrect");
    verify(initial.median == changed.median && initial.mean == changed.mean && initial.divisor == changed.divisor,
           "test value changed training statistics");
    // Check median imputation and the fallbacks for constant or entirely missing training columns.
    verify(before.transform(fixture.rows[2]).features[4] == 0.0, "numeric missing cell was not median-imputed");
    verify(before.features()[2].zero_variance && before.features()[2].divisor == 1 && test.features[5] == 0,
           "constant numeric handling incorrect");
    verify(before.features()[3].all_missing && before.features()[3].median == 0 &&
           before.features()[3].divisor == 1 && test.features[6] == 5, "all-missing numeric handling incorrect");
    fixture.rows[3].label = "test-only-label";
    bool rejected = false;
    try {
        before.transform(fixture.rows[3]);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    verify(rejected, "test-only label was accepted");
    std::cout << std::setprecision(16) << "PASS categorical leakage: train=[A,B], test=C, vector=[0,0,0,1], "
              << "missing=[0,0,1,0]\nPASS numeric leakage: test=1000000 -> -1000000000000, median="
              << initial.median << " -> " << changed.median << ", mean=" << initial.mean << " -> " << changed.mean
              << ", stddev=" << initial.divisor << " -> " << changed.divisor << ", differences=[0,0,0]\n"
              << "PASS zero variance, all-missing numeric fallback, and unseen-label rejection\n";
}

// Keep identical predictor profiles together while retaining all five source observations.
void verify_grouped_split() {
    RawDataset fixture;
    fixture.rows = {{1, "X", {"A"}, 1}, {2, "X", {"A"}, 1}, {3, "X", {"B"}, 3},
                    {4, "Y", {"C"}, 4}, {5, "Y", {"D"}, 5}};
    const auto split = stratified_split(fixture, 327);
    const auto in_train = [&](std::size_t row) {
        return std::binary_search(split.train.begin(), split.train.end(), row);
    };
    verify(split.train.size() == 3 && split.test.size() == 2, "grouped split missed feasible class quotas");
    verify(in_train(0) == in_train(1) && in_train(0) != in_train(2), "repeated profile crossed partitions");
    verify(in_train(3) != in_train(4), "singleton class coverage was lost");
    std::cout << "PASS grouped split: all 5 source rows retained; rows 1 and 2 share one partition\n";
}

// Check that a prepared dataset can supply a finite batch and evaluation rows.
void smoke(const std::filesystem::path& directory) {
    constexpr std::uint32_t seed = 327;
    const auto raw = read_dataset(directory);
    const auto split = stratified_split(raw, seed);
    const auto state = Preprocessor::fit(raw, split.train);
    const auto class_count = state.labels().size();
    NeuralNetwork model(state.width(), 4, class_count, seed);
    std::vector<LabeledExample> batch;
    std::vector<std::size_t> per_class(class_count);
    for (const auto index : split.train) {
        auto encoded = state.transform(raw.rows.at(index));
        if (per_class[encoded.label] < 2) {
            ++per_class[encoded.label];
            batch.push_back(std::move(encoded));
        }
        if (batch.size() == 2 * class_count) {
            break;
        }
    }
    verify(batch.size() == 2 * class_count, "smoke batch lacks classes");
    const double before = model.loss(batch.front());
    model.train_batch(batch, 0.1);
    const double after = model.loss(batch.front());
    verify(std::isfinite(before) && std::isfinite(after), "non-finite smoke loss");
    std::cout << std::setprecision(12) << "PASS smoke " << directory.filename().string() << " width=" << state.width()
              << " classes=" << class_count << " batch_rows=" << batch.size() << " updates=1 first_train_loss="
              << before << " -> " << after << " heldout_prediction_indices=";
    for (std::size_t i = 0; i < 4; ++i) {
        const auto encoded = state.transform(raw.rows.at(split.test.at(i)));
        const auto prediction = model.predict(encoded.features);
        verify(prediction < class_count, "smoke prediction outside class range");
        std::cout << (i == 0 ? "" : ",") << prediction;
    }
    std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            verify_leakage();
            verify_grouped_split();
        } else if (argc == 2) {
            const std::filesystem::path normalized(argv[1]);
            smoke(normalized / "iris");
            smoke(normalized / "credit");
        } else {
            throw std::invalid_argument("usage: preprocessing_tests [normalized datasets directory]");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return 0;
}
