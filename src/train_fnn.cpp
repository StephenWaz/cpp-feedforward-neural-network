#include "dataset.h"
#include "metrics.h"
#include "training.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <stdexcept>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace {

using namespace ese327;
using Clock = std::chrono::steady_clock;
static_assert(Clock::is_steady, "algorithm timing requires a monotonic clock");

struct Memory {
    double peak_mib;
    double current_mib;
    unsigned long pid;
};

// Read current and peak working set for this Windows process.
Memory process_memory() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) ||
        counters.PeakWorkingSetSize == 0 || counters.PeakWorkingSetSize < counters.WorkingSetSize) {
        throw std::runtime_error("cannot read valid process working-set counters");
    }
    constexpr double bytes_per_mib = 1024.0 * 1024.0;
    return {counters.PeakWorkingSetSize / bytes_per_mib, counters.WorkingSetSize / bytes_per_mib, GetCurrentProcessId()};
#else
    throw std::runtime_error("peak working-set measurement currently requires Windows");
#endif
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Check that the seed fits the random engine's 32-bit input.
std::uint32_t seed_from(const std::string& text) {
    const auto seed = read_index(text);
    if (seed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("seed exceeds the 32-bit range");
    }
    return static_cast<std::uint32_t>(seed);
}

// Use one example's gradient norm as a training diagnostic.
double gradient_norm(const NeuralNetwork& model, const LabeledExample& sample) {
    const auto gradient = model.gradients(sample);
    double norm = 0.0;
    for (const auto* block : {&gradient.hidden_weights, &gradient.hidden_biases,
                              &gradient.output_weights, &gradient.output_biases}) {
        for (const double value : *block) {
            norm = std::hypot(norm, value);
        }
    }
    return norm;
}

// Hash parameter blocks in a fixed order to compare model states across equivalent runs.
std::uint64_t parameter_fingerprint(const NeuralNetwork& model) {
    const auto& parameters = model.parameters();
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto* block : {&parameters.hidden_weights, &parameters.hidden_biases,
                              &parameters.output_weights, &parameters.output_biases}) {
        for (const auto& value : *block) {
            std::uint64_t bits;
            static_assert(sizeof(value) == sizeof(bits), "fingerprint requires 64-bit doubles");
            std::memcpy(&bits, &value, sizeof(bits));
            for (int byte = 0; byte < 8; ++byte) {
                hash = (hash ^ (bits & 0xff)) * 1099511628211ULL;
                bits >>= 8;
            }
        }
    }
    return hash;
}

// Collect actual label indices in the same order used for prediction.
std::vector<std::size_t> labels_of(const PreparedData& data) {
    std::vector<std::size_t> labels;
    labels.reserve(data.rows.size());
    for (const auto& row : data.rows) {
        labels.push_back(row.label);
    }
    return labels;
}

struct Checkpoint {
    std::size_t epoch;
    std::size_t updates;
    double training_s;
    Evaluation train;
    Evaluation validation;
    double probe_gradient;
};

// Include the extra loss and diagnostics columns only in study modes.
void write_benchmark_header(bool study) {
    std::cout << "epoch,updates,rows_seen,input_width,classes,train_rows,test_rows,training_s,prediction_s,algorithm_s,"
                 "peak_mib,current_mib,pid,parameter_fingerprint,accuracy,confusion,predictions";
    if (study) {
        std::cout << ",train_loss,test_loss,diagnostics_s";
    }
    std::cout << '\n';
}

// Write one CSV record. Use pipes inside fields for confusion cells and predictions.
void write_benchmark(std::size_t epochs, std::size_t updates, const PreparedData& train,
                     double training_s, double prediction_s, const Memory& memory,
                     std::uint64_t fingerprint, const ClassificationReport& report,
                     const std::vector<std::size_t>& predictions) {
    std::cout << epochs << ',' << updates << ',' << epochs * train.rows.size() << ',' << train.width << ','
              << train.classes << ',' << train.rows.size() << ',' << predictions.size() << ',' << training_s << ','
              << prediction_s << ',' << training_s + prediction_s << ',' << memory.peak_mib << ',' << memory.current_mib
              << ',' << memory.pid << ',' << std::hex << fingerprint << std::dec << ',' << report.accuracy << ',';
    for (std::size_t actual = 0; actual < train.classes; ++actual) {
        for (std::size_t predicted = 0; predicted < train.classes; ++predicted) {
            if (actual != 0 || predicted != 0) {
                std::cout << '|';
            }
            std::cout << report.confusion[actual][predicted];
        }
    }
    std::cout << ',';
    for (std::size_t i = 0; i < predictions.size(); ++i) {
        std::cout << (i == 0 ? "" : "|") << predictions[i];
    }
}

// Average per-example losses without changing the model.
double mean_loss(const NeuralNetwork& model, const PreparedData& data) {
    double total = 0.0;
    for (const auto& row : data.rows) {
        total += model.loss(row);
    }
    return total / data.rows.size();
}

}  // namespace

int main(int argc, char** argv) {
    // Read the optional output mode after the two input paths and six training arguments.
    const std::string mode = argc == 10 ? argv[9] : "";
    const bool trajectory = mode == "--trajectory";
    const bool study = mode == "--study" || trajectory;
    if ((argc != 9 && argc != 10) || (!mode.empty() && mode != "--final-only" && mode != "--benchmark" && !study)) {
        std::cerr << "Usage: train_fnn <train.csv> <evaluation.csv|-> <width> <rate> <batch> <epochs> "
                     "<init-seed> <shuffle-seed> [--final-only|--benchmark|--study|--trajectory]\n";
        return 2;
    }
    try {
        // Load prepared matrices and validate evaluation width and class indices against training.
        const auto train = load_prepared_csv(argv[1]);
        const bool has_validation = std::string(argv[2]) != "-";
        const auto validation = has_validation ? load_prepared_csv(argv[2], train.classes) : PreparedData{};
        if (has_validation && validation.width != train.width) {
            throw std::invalid_argument("training and evaluation widths differ");
        }
        const auto width = read_index(argv[3]);
        const auto rate = read_number(argv[4]);
        const auto batch = read_index(argv[5]);
        const auto epochs = read_index(argv[6]);
        if (epochs == 0) {
            throw std::invalid_argument("epoch budget must be positive");
        }
        const auto init_seed = seed_from(argv[7]);
        const auto shuffle_seed = seed_from(argv[8]);
        const bool final_only = argc == 10;
        const bool benchmark = mode == "--benchmark" || study;
        if (benchmark && (!has_validation || (trajectory && epochs != 400))) {
            throw std::invalid_argument("benchmark mode requires an evaluation CSV");
        }

        std::vector<std::size_t> train_counts(train.classes);
        if (!benchmark) {
            for (const auto& row : train.rows) {
                ++train_counts[row.label];
            }
        }
        const auto majority = static_cast<std::size_t>(std::max_element(train_counts.begin(), train_counts.end()) - train_counts.begin());
        const auto validation_labels = labels_of(validation);
        const auto majority_count = std::count(validation_labels.begin(), validation_labels.end(), majority);

        auto start = Clock::now();
        // Size input and output layers from the prepared data and seed initialization separately from shuffling.
        NeuralNetwork model(train.width, width, train.classes, init_seed);
        Trainer trainer(batch, rate, shuffle_seed);
        double training_s = seconds_since(start);
        double diagnostics_s = 0.0;
        std::size_t updates = 0;
        if (benchmark) {
            std::cout.imbue(std::locale::classic());
            std::cout << std::setprecision(17);
            write_benchmark_header(study);
        }
        // Intermediate checkpoints can record training loss without evaluating the holdout.
        const auto emit_study_checkpoint = [&](std::size_t epoch, bool score) {
            if (!score) {
                const auto begin = Clock::now();
                const double loss = mean_loss(model, train);
                const auto fingerprint = parameter_fingerprint(model);
                diagnostics_s += seconds_since(begin);
                std::cout << epoch << ',' << updates << ',' << epoch * train.rows.size() << ',' << train.width << ','
                          << train.classes << ',' << train.rows.size() << ',' << validation.rows.size() << ','
                          << training_s << ",,,,,," << std::hex << fingerprint << std::dec << ",,,," << loss
                          << ",," << diagnostics_s << '\n';
                return;
            }
            const auto begin = Clock::now();
            const auto predicted = predict_all(model, validation.rows);
            const double prediction_s = seconds_since(begin);
            const auto diagnostic_start = Clock::now();
            const auto report = classification_report(predicted, validation_labels, train.classes);
            const auto fingerprint = parameter_fingerprint(model);
            // Sample after required evaluation and before supplemental loss passes and serialization.
            const auto memory = process_memory();
            const double train_loss = mean_loss(model, train);
            const double test_loss = mean_loss(model, validation);
            diagnostics_s += seconds_since(diagnostic_start);
            write_benchmark(epoch, updates, train, training_s, prediction_s, memory, fingerprint, report, predicted);
            std::cout << ',' << train_loss << ',' << test_loss << ',' << diagnostics_s << '\n';
        };
        std::vector<Checkpoint> checkpoints;
        // Track diagnostics separately from the measured training time.
        const auto checkpoint = [&](std::size_t epoch) {
            const auto begin = Clock::now();
            checkpoints.push_back({epoch, updates, training_s, evaluate(model, train.rows),
                                   has_validation ? evaluate(model, validation.rows) : Evaluation{},
                                   gradient_norm(model, train.rows.front())});
            diagnostics_s += seconds_since(begin);
        };
        if (!final_only) {
            checkpoint(0);
        }
        if (trajectory) {
            emit_study_checkpoint(0, false);
        }
        // Time each pass over the training data, excluding checkpoint work.
        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            start = Clock::now();
            updates += trainer.epoch(model, train.rows);
            training_s += seconds_since(start);
            const auto completed = epoch + 1;
            if (trajectory && (completed == 25 || completed == 50 || completed == 100 || completed == 200)) {
                emit_study_checkpoint(completed, completed == 50);
            }
            if (!final_only && completed != epochs && (completed == 1 || completed == 5 || completed == 10 ||
                completed == 25 || completed == 50 || completed == 100)) {
                checkpoint(completed);
            }
        }
        if (study) {
            emit_study_checkpoint(epochs, true);
            return 0;
        }
        start = Clock::now();
        // Measure the final prediction pass separately from fitting and metric calculation.
        const auto predictions = has_validation ? predict_all(model, validation.rows) : std::vector<std::size_t>{};
        const double prediction_s = has_validation ? seconds_since(start) : 0.0;
        if (benchmark) {
            const auto report = classification_report(predictions, validation_labels, train.classes);
            const auto fingerprint = parameter_fingerprint(model);
            const auto memory = process_memory();
            std::cout.imbue(std::locale::classic());
            std::cout << std::setprecision(17);
            write_benchmark(epochs, updates, train, training_s, prediction_s, memory, fingerprint, report, predictions);
            std::cout << '\n';
            return 0;
        }
        checkpoint(epochs);
        start = Clock::now();
        const auto report = has_validation
            ? std::optional<ClassificationReport>(classification_report(predictions, validation_labels, train.classes))
            : std::nullopt;
        const auto fingerprint = parameter_fingerprint(model);
        diagnostics_s += seconds_since(start);
        const auto memory = process_memory();

        std::cout.imbue(std::locale::classic());
        std::cout << std::setprecision(17);
        std::cout << "epoch,updates,rows_seen,input_width,classes,train_rows,validation_rows,training_s,train_loss,"
                     "validation_loss,train_accuracy,validation_accuracy,majority_validation_accuracy,"
                     "train_hidden_saturated_fraction,probe_gradient_l2,prediction_s,algorithm_s,diagnostics_s,"
                     "peak_mib,current_mib,pid,parameter_fingerprint,validation_confusion\n";
        // Write checkpoint diagnostics and put final resource measurements on the last row.
        for (const auto& entry : checkpoints) {
            std::cout << entry.epoch << ',' << entry.updates << ',' << entry.epoch * train.rows.size() << ','
                      << train.width << ',' << train.classes << ',' << train.rows.size() << ',' << validation.rows.size()
                      << ',' << entry.training_s << ',' << entry.train.loss << ',';
            if (has_validation) {
                std::cout << entry.validation.loss;
            }
            std::cout << ',' << entry.train.accuracy << ',';
            if (has_validation) {
                std::cout << entry.validation.accuracy << ',' << static_cast<double>(majority_count) / validation.rows.size();
            } else {
                std::cout << ',';
            }
            std::cout << ',' << entry.train.saturated_hidden_fraction << ',' << entry.probe_gradient;
            if (entry.epoch == epochs) {
                std::cout << ',' << prediction_s << ',' << training_s + prediction_s << ',' << diagnostics_s << ','
                          << memory.peak_mib << ',' << memory.current_mib << ',' << memory.pid << ',' << std::hex
                          << fingerprint << std::dec << ',';
                if (report) {
                    for (std::size_t actual = 0; actual < train.classes; ++actual) {
                        for (std::size_t predicted = 0; predicted < train.classes; ++predicted) {
                            if (actual != 0 || predicted != 0) {
                                std::cout << '|';
                            }
                            std::cout << report->confusion[actual][predicted];
                        }
                    }
                }
            } else {
                std::cout << ",,,,,,,,";
            }
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "FNN run failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
