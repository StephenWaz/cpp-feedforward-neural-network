#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace ese327 {

enum class FeatureKind { numeric, categorical };

struct RawFeature {
    std::string name;
    FeatureKind kind;
};

// A normalized observation keeps its original ID, label, and feature fields.
struct RawRow {
    std::size_t source_id;
    std::string label;
    std::vector<std::string> values;
    std::size_t profile_id = 0;  // ID of the first source record with these predictors.
};

// Store the schema alongside the usable observations and source counts.
struct RawDataset {
    std::vector<RawFeature> features;
    std::vector<RawRow> rows;
    std::size_t source_rows = 0;
    std::size_t missing_targets = 0;
    std::size_t duplicate_rows = 0;
};

// Both partitions contain indices into the dataset's row vector.
struct DatasetSplit {
    std::vector<std::size_t> train;
    std::vector<std::size_t> test;
};

// Read normalized files, optionally restricting them to a set of source IDs.
RawDataset read_dataset(const std::filesystem::path& directory,
                        const std::set<std::size_t>* allowed_ids = nullptr);
// Assign whole predictor profiles to approximately stratified partitions.
DatasetSplit stratified_split(const RawDataset& dataset, std::uint32_t seed, std::size_t train_tenths = 7);
double read_number(const std::string& value);
std::size_t read_index(const std::string& value);

}  // namespace ese327
