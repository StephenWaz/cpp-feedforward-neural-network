#include "dataset.h"
#include "preprocessing.h"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>

namespace {

using namespace ese327;
namespace fs = std::filesystem;

std::ofstream output(const fs::path& path) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot write " + path.string());
    }
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    return stream;
}

// Read a list of original source IDs when the caller supplies a fixed partition.
std::set<std::size_t> read_ids(const fs::path& path) {
    std::ifstream stream(path);
    std::set<std::size_t> ids;
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!ids.insert(read_index(line)).second) {
            throw std::invalid_argument("duplicate row ID in outer training allowlist");
        }
    }
    if (!stream.eof() || ids.empty()) {
        throw std::invalid_argument("empty or unreadable outer training allowlist");
    }
    return ids;
}

// Transform rows into numeric CSV and export their source IDs beside the matrix.
std::vector<std::size_t> write_partition(const fs::path& directory, const std::string& name,
                                         const RawDataset& raw, const std::vector<std::size_t>& indices,
                                         const Preprocessor& state) {
    auto matrix = output(directory / (name + ".csv"));
    auto ids = output(directory / (name + "_ids.txt"));
    for (std::size_t i = 0; i < state.width(); ++i) {
        matrix << 'x' << i << ',';
    }
    matrix << "label\n";
    std::vector<std::size_t> counts(state.labels().size());
    for (const auto index : indices) {
        const auto& row = raw.rows.at(index);
        const auto encoded = state.transform(row);
        ids << row.source_id << '\n';
        for (const auto value : encoded.features) {
            matrix << value << ',';
        }
        matrix << encoded.label << '\n';
        ++counts[encoded.label];
    }
    ids.close();
    matrix.close();
    return counts;
}

// Record the fitted statistics and column layout used to encode the partitions.
void write_state(const fs::path& directory, const Preprocessor& state) {
    auto features = output(directory / "fitted_features.tsv");
    auto columns = output(directory / "encoded_columns.tsv");
    features << "feature\tkind\toffset\twidth\tmedian\tmean\tdivisor\tzero_variance\tall_missing\n";
    columns << "index\tfeature\trole\tcategory\n";
    for (const auto& feature : state.features()) {
        features << feature.source.name << '\t';
        if (feature.source.kind == FeatureKind::numeric) {
            features << "numeric\t" << feature.offset << "\t1\t" << feature.median << '\t'
                     << feature.mean << '\t' << feature.divisor << '\t' << feature.zero_variance
                     << '\t' << feature.all_missing << '\n';
            columns << feature.offset << '\t' << feature.source.name << "\tnumeric\t\n";
        } else {
            features << "categorical\t" << feature.offset << '\t' << feature.width()
                     << "\t\t\t\t\t" << feature.all_missing << '\n';
            auto index = feature.offset;
            for (const auto& category : feature.categories) {
                columns << index++ << '\t' << feature.source.name << "\tcategory\t" << category << '\n';
            }
            columns << index << '\t' << feature.source.name << "\tmissing\t\n"
                    << index + 1 << '\t' << feature.source.name << "\tunknown\t\n";
        }
    }
    features.close();
    columns.close();
}

// Save the label map, class counts, and dataset and split summary.
void write_metadata(const fs::path& directory, const RawDataset& raw, const Preprocessor& state,
                    const std::vector<std::size_t>& train, const std::vector<std::size_t>& test,
                    std::uint32_t seed) {
    auto labels = output(directory / "labels.tsv");
    auto counts = output(directory / "class_counts.tsv");
    labels << "index\toriginal_label\n";
    counts << "index\toriginal_label\ttrain\ttest\n";
    for (std::size_t i = 0; i < state.labels().size(); ++i) {
        labels << i << '\t' << state.labels()[i] << '\n';
        counts << i << '\t' << state.labels()[i] << '\t' << train[i] << '\t' << test[i] << '\n';
    }
    auto summary = output(directory / "summary.tsv");
    summary << "source_rows\tcleaned_rows\tmissing_targets\tduplicate_rows\traw_features\tencoded_features\tclasses\tseed\n"
            << raw.source_rows << '\t' << raw.rows.size() << '\t' << raw.missing_targets << '\t'
            << raw.duplicate_rows << '\t' << raw.features.size() << '\t' << state.width() << '\t'
            << state.labels().size() << '\t' << seed << '\n';
    labels.close();
    counts.close();
    summary.close();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "Usage: prepare_dataset <normalized directory> <output directory> <seed> [train IDs [test IDs]]\n";
        return 2;
    }

    try {
        const std::string seed_text = argv[3];
        std::uint32_t seed = 0;
        const auto* end = seed_text.data() + seed_text.size();
        const auto parsed = std::from_chars(seed_text.data(), end, seed);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            throw std::invalid_argument("seed must be a 32-bit unsigned integer");
        }
        const bool inner = argc == 5;
        const bool fixed = argc == 6;
        const auto training_ids = argc >= 5 ? read_ids(argv[4]) : std::set<std::size_t>{};
        auto ids = training_ids;
        if (fixed) {
            for (const auto id : read_ids(argv[5])) {
                if (!ids.insert(id).second) {
                    throw std::invalid_argument("fixed train and test ID sets overlap");
                }
            }
        }
        // Load normalized observations, optionally limiting the input to the supplied IDs.
        const auto raw = read_dataset(argv[1], argc >= 5 ? &ids : nullptr);
        // Use supplied memberships or create a seeded grouped split.
        DatasetSplit split;
        if (fixed) {
            for (std::size_t index = 0; index < raw.rows.size(); ++index) {
                auto& partition = training_ids.count(raw.rows[index].source_id) ? split.train : split.test;
                partition.push_back(index);
            }
        } else {
            split = stratified_split(raw, seed, inner ? 8 : 7);
        }
        // Fit on training rows and reuse that state for both exports.
        const auto state = Preprocessor::fit(raw, split.train);
        const fs::path directory = argv[2];
        fs::create_directories(directory);
        const auto train = write_partition(directory, "train", raw, split.train, state);
        const auto test = write_partition(directory, inner ? "validation" : "test", raw, split.test, state);
        write_state(directory, state);
        write_metadata(directory, raw, state, train, test, seed);
    } catch (const std::exception& error) {
        std::cerr << "Dataset preparation failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
