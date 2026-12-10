#include "dataset.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>

namespace ese327 {
namespace {

std::vector<std::string> fields(std::string line) {
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    std::vector<std::string> values;
    std::size_t begin = 0;
    for (auto end = line.find('\t'); end != std::string::npos; end = line.find('\t', begin)) {
        values.push_back(line.substr(begin, end - begin));
        begin = end + 1;
    }
    values.push_back(line.substr(begin));
    return values;
}

std::ifstream open_input(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path.string());
    }
    return stream;
}

// Use a consistent numeric spelling when comparing predictor profiles.
std::string canonical_number(const std::string& value) {
    const double number = read_number(value);
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), number == 0.0 ? 0.0 : number);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("cannot canonicalize numeric feature");
    }
    return {buffer, result.ptr};
}

void shuffle_rows(std::vector<std::size_t>& rows, std::mt19937& engine) {
    constexpr std::uint64_t range = std::uint64_t{1} << 32;
    if (rows.size() > range) {
        throw std::length_error("class size exceeds the split generator's range");
    }
    for (std::size_t remaining = rows.size(); remaining > 1; --remaining) {
        const auto limit = range - range % remaining;
        auto draw = engine();
        while (draw >= limit) {
            draw = engine();
        }
        std::swap(rows[remaining - 1], rows[draw % remaining]);
    }
}

}  // namespace

// Accept only a complete finite numeric field.
double read_number(const std::string& value) {
    double result = 0.0;
    const auto* end = value.data() + value.size();
    const auto* begin = value.data();
    if (begin != end && *begin == '+') {
        ++begin;
    }
    const auto conversion = std::from_chars(begin, end, result);
    if (conversion.ec != std::errc{} || conversion.ptr != end || !std::isfinite(result)) {
        throw std::invalid_argument("invalid finite numeric feature: " + value);
    }
    return result;
}

// Read a nonnegative integer and reject trailing characters.
std::size_t read_index(const std::string& value) {
    std::size_t result = 0;
    const auto* end = value.data() + value.size();
    const auto conversion = std::from_chars(value.data(), end, result);
    if (conversion.ec != std::errc{} || conversion.ptr != end) {
        throw std::invalid_argument("invalid unsigned integer: " + value);
    }
    return result;
}

// Read the feature schema and validate the normalized records against it.
RawDataset read_dataset(const std::filesystem::path& directory, const std::set<std::size_t>* allowed_ids) {
    RawDataset result;
    auto schema = open_input(directory / "schema.tsv");
    std::set<std::string> names;
    std::string line;
    while (std::getline(schema, line)) {
        const auto entry = fields(line);
        if (entry.size() != 2 || entry[0].empty() || !names.insert(entry[0]).second ||
            (entry[1] != "numeric" && entry[1] != "categorical")) {
            throw std::invalid_argument("invalid feature schema row");
        }
        result.features.push_back({entry[0], entry[1] == "numeric" ? FeatureKind::numeric : FeatureKind::categorical});
    }
    if (!schema.eof() || result.features.empty()) {
        throw std::runtime_error("empty or unreadable feature schema");
    }

    auto rows = open_input(directory / "rows.tsv");
    std::map<std::vector<std::string>, std::pair<std::string, std::size_t>> seen;
    // Keep original one-based line IDs even when an ID list selects only some rows.
    std::size_t source_id = 0;
    while (std::getline(rows, line)) {
        ++source_id;
        if (allowed_ids && allowed_ids->count(source_id) == 0) {
            continue;
        }
        ++result.source_rows;
        auto entry = fields(line);
        if (entry.size() != result.features.size() + 2 || entry[0] != std::to_string(source_id)) {
            throw std::invalid_argument("wrong field count or source row ID at row " + std::to_string(source_id));
        }
        if (entry[1].empty()) {
            ++result.missing_targets;
            continue;
        }
        const std::vector<std::string> values(entry.begin() + 2, entry.end());
        // Group observations with identical predictors, using numeric values rather than their spelling.
        auto key = values;
        for (std::size_t column = 0; column < key.size(); ++column) {
            if (result.features[column].kind == FeatureKind::numeric && !key[column].empty()) {
                key[column] = canonical_number(key[column]);
            }
        }
        const auto inserted = seen.emplace(std::move(key), std::make_pair(entry[1], source_id));
        if (!inserted.second) {
            if (inserted.first->second.first != entry[1]) {
                throw std::invalid_argument("identical predictors have conflicting targets at row " + entry[0]);
            }
            ++result.duplicate_rows;
        }
        // Keep each labeled observation and record which shared profile it belongs to.
        result.rows.push_back({source_id, std::move(entry[1]), values, inserted.first->second.second});
    }
    if (!rows.eof() || result.rows.empty()) {
        throw std::runtime_error("empty or unreadable dataset");
    }
    if (allowed_ids && result.rows.size() != allowed_ids->size()) {
        throw std::invalid_argument("training allowlist contains an absent or invalid source row");
    }
    return result;
}

// Split by class so each partition has a similar class mix where group sizes allow.
DatasetSplit stratified_split(const RawDataset& dataset, std::uint32_t seed, std::size_t train_tenths) {
    if (train_tenths < 1 || train_tenths > 9) {
        throw std::invalid_argument("training fraction must be between one and nine tenths");
    }
    std::map<std::string, std::vector<std::size_t>> classes;
    for (std::size_t row = 0; row < dataset.rows.size(); ++row) {
        if (dataset.rows[row].label.empty()) {
            throw std::invalid_argument("split requires cleaned, nonempty labels");
        }
        classes[dataset.rows[row].label].push_back(row);
    }
    if (classes.size() < 2) {
        throw std::invalid_argument("classification requires at least two classes");
    }
    DatasetSplit result;
    std::mt19937 engine(seed);
    for (auto& entry : classes) {
        const auto& rows = entry.second;
        if (rows.size() < 2) {
            throw std::invalid_argument("class has fewer than two usable records: " + entry.first);
        }
        std::map<std::size_t, std::vector<std::size_t>> profiles;
        for (const auto row : rows) {
            const auto& example = dataset.rows[row];
            const auto profile = example.profile_id == 0 ? example.source_id : example.profile_id;
            profiles[profile].push_back(row);
        }
        if (profiles.size() < 2) {
            throw std::invalid_argument("class has fewer than two distinct predictor profiles: " + entry.first);
        }
        std::vector<std::size_t> order;
        for (const auto& profile : profiles) {
            order.push_back(profile.first);
        }
        // Shuffle entire profiles and assign them without splitting repeated observations.
        shuffle_rows(order, engine);
        const auto floor_train = rows.size() / 10 * train_tenths + rows.size() % 10 * train_tenths / 10;
        const auto target = std::clamp(floor_train, std::size_t{1}, rows.size() - 1);
        std::set<std::size_t> train_profiles;
        auto remaining = target;
        for (const auto profile : order) {
            const auto size = profiles.at(profile).size();
            if (size <= remaining) {
                train_profiles.insert(profile);
                remaining -= size;
            }
        }
        if (train_profiles.empty()) {
            const auto smallest = std::min_element(order.begin(), order.end(), [&](auto left, auto right) {
                return profiles.at(left).size() < profiles.at(right).size();
            });
            train_profiles.insert(*smallest);
        }
        for (const auto& profile : profiles) {
            auto& partition = train_profiles.count(profile.first) != 0 ? result.train : result.test;
            partition.insert(partition.end(), profile.second.begin(), profile.second.end());
        }
    }
    // Return both partitions in source order for reproducible exports.
    std::sort(result.train.begin(), result.train.end());
    std::sort(result.test.begin(), result.test.end());
    return result;
}

}  // namespace ese327
