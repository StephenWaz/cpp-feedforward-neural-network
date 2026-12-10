"""Acquire original UCI files and adapt their syntax to a common raw TSV."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import date
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
from urllib.request import urlopen
import zipfile


UCI = "https://archive.ics.uci.edu"
DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Candidate:
    key: str
    uci_id: int
    member: str
    target_at: int
    reason: str
    selected: bool = True
    syntax: str = "csv"


CANDIDATES = (
    Candidate("iris", 53, "bezdekIris.data", -1, "Small balanced three-class numeric reference"),
    Candidate("wine", 109, "wine.data", 0, "Small multiclass task with 13 measurements on different scales"),
    Candidate("wdbc", 17, "wdbc.data", 1, "Small binary task with 30 correlated numeric measurements"),
    Candidate("votes", 105, "house-votes-84.data", 0, "Small categorical binary task with unknown votes"),
    Candidate("car", 19, "car.data", -1, "Imbalanced four-class task with categorical and ordinal tokens"),
    Candidate("mushroom", 73, "agaricus-lepiota.data", 0, "Large categorical width, missingness, rare levels"),
    Candidate("credit", 27, "crx.data", -1, "Mixed nominal and numeric inputs with both kinds of missingness"),
    Candidate("dry_bean", 602, "DryBeanDataset/Dry_Bean_Dataset.arff", -1,
              "Large numeric dataset with seven imbalanced classes", syntax="arff"),
    Candidate("magic", 159, "magic04.data", -1, "Largest row count and numeric-only binary scaling benchmark"),
    Candidate("banknote", 267, "data_banknote_authentication.txt", -1, "Medium binary task with four numeric inputs"),
    Candidate("waveform", 108, "waveform-+noise.data.Z", -1,
              "40 numeric inputs including 19 intentionally noise-only attributes", syntax="compress"),
)


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def fetch(url):
    with urlopen(url, timeout=45) as response:
        return response.read()


def cached_download(folder, filename, url, dates, today):
    path = folder / filename
    if not path.exists():
        content = fetch(url)
        path.write_bytes(content)
        dates[filename] = today
        (folder / "retrieval_dates.json").write_text(json.dumps(dates, indent=2) + "\n", encoding="utf-8")
    if filename not in dates:
        raise ValueError(f"{path} has no recorded retrieval date")
    return path.read_bytes()


def read_source(candidate, source, metadata, gzip_executable):
    if candidate.syntax == "compress":
        content = subprocess.run([gzip_executable, "-dc"], input=source,
                                 capture_output=True, check=True).stdout
        columns = [f"wave_{index:02d}" for index in range(1, 41)] + ["class"]
        records = csv.reader(io.StringIO(content.decode("ascii")))
        return columns, records, {"class": "Target"}, ["numeric"] * 40

    variables = metadata["variables"]
    columns = [v["name"] for v in variables]
    if candidate.key == "credit":
        columns = [f"A{index}" for index in range(1, 17)]
    if candidate.key == "glass":
        # The headerless original keeps its identifier first.
        columns.remove("Id_number")
        columns.insert(0, "Id_number")
    content = source.decode("utf-8-sig")
    if candidate.syntax == "arff":
        header, marker, content = content.partition("@DATA")
        if not marker:
            raise ValueError("Dry Bean ARFF is missing @DATA")
        aliases = {"AspectRation": "AspectRatio", "roundness": "Roundness"}
        arff_columns = [line.split()[1] for line in header.splitlines() if line.startswith("@ATTRIBUTE ")]
        arff_columns = [aliases.get(name, name) for name in arff_columns]
        if arff_columns != columns:
            raise ValueError("Dry Bean ARFF and UCI metadata columns differ")

    roles = {v["name"]: v["role"] for v in variables}
    kinds = {v["name"]: "categorical" if v["type"] in {"Categorical", "Binary"} else "numeric"
             for v in variables if v["role"] == "Feature"}
    if candidate.key == "yeast":
        kinds["erl"] = "categorical"  # Metadata describes presence/absence despite its storage type.
    if candidate.syntax == "spaces":
        records = (line.split() for line in content.splitlines())
    else:
        records = csv.reader(io.StringIO(content))
    return columns, records, roles, [kinds[name] for name in columns if roles[name] == "Feature"]


def adapt(candidate, source, metadata, gzip_executable):
    columns, records, roles, kinds = read_source(candidate, source, metadata, gzip_executable)
    target = columns[candidate.target_at]
    if [name for name in columns if roles.get(name) == "Target"] != [target]:
        raise ValueError(f"{candidate.key}: target metadata and source position disagree")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{candidate.key}: duplicate source column name")
    feature_indices = [i for i, name in enumerate(columns) if roles.get(name, "Feature") == "Feature"]
    features = [columns[i] for i in feature_indices]
    if len(kinds) != len(features):
        raise ValueError(f"{candidate.key}: schema and feature counts differ")

    normalized = []
    counts, missing = Counter(), Counter()
    observed = [set() for _ in features]
    groups = defaultdict(set)
    duplicate_rows = 0
    target_missing = 0
    for fields in records:
        if not any(field.strip() for field in fields):
            continue
        if len(fields) != len(columns):
            raise ValueError(f"{candidate.key}: wrong field count at record {len(normalized) + 1}")
        fields = ["" if field.strip() in {"", "?"} else field.strip() for field in fields]
        if any("\t" in field or "\n" in field or "\r" in field for field in fields):
            raise ValueError(f"{candidate.key}: source field contains a TSV separator")
        values = [fields[i] for i in feature_indices]
        label = fields[candidate.target_at]
        normalized.append([len(normalized) + 1, label, *values])
        for name, value, seen in zip(features, values, observed):
            if value == "":
                missing[name] += 1
            else:
                seen.add(value)
        if not label:
            target_missing += 1
            continue
        counts[label] += 1
        key = tuple(float(value) if value and kind == "numeric" else value
                    for kind, value in zip(kinds, values))
        if any(isinstance(value, float) and not math.isfinite(value) for value in key):
            raise ValueError(f"{candidate.key}: non-finite raw feature")
        if label in groups[key]:
            duplicate_rows += 1
        else:
            groups[key].add(label)

    if len(normalized) != metadata["num_instances"]:
        raise ValueError(f"{candidate.key}: source record count disagrees with UCI metadata")
    conflicts = sum(len(labels) > 1 for labels in groups.values())
    if candidate.selected and conflicts:
        raise ValueError(f"{candidate.key}: identical predictors have conflicting targets")
    constant_raw = [name for name, kind, seen in zip(features, kinds, observed)
                    if (len({float(value) for value in seen}) if kind == "numeric"
                        else len(seen) + (missing[name] > 0)) == 1]
    estimated_width = sum(1 if kind == "numeric" else len(seen) + 2 for kind, seen in zip(kinds, observed))
    ids = {name: "UCI marks this field as an identifier" for name in columns if roles.get(name) == "ID"}
    return features, kinds, normalized, {
        "rows_before_cleaning": len(normalized), "rows_after_missing_target_removal": sum(counts.values()),
        "source_columns": len(columns), "raw_features": len(features), "target": target,
        "target_source_column_1_based": columns.index(target) + 1, "classes": len(counts),
        "class_counts_raw": json.dumps(dict(sorted(counts.items()))),
        "numeric_features": kinds.count("numeric"), "categorical_features": kinds.count("categorical"),
        "feature_types_in_source_order": json.dumps(dict(zip(features, kinds))),
        "missing_feature_cells": sum(missing.values()), "missing_by_feature": json.dumps(dict(missing)),
        "rows_with_missing_features": sum("" in row[2:] for row in normalized),
        "missing_target_rows": target_missing, "duplicate_rows": duplicate_rows, "conflicting_predictor_groups": conflicts,
        "identifier_removal": json.dumps(ids), "raw_constant_features": json.dumps(constant_raw),
        "width_upper_bound_from_raw_cardinalities": estimated_width,
    }


def prepare(candidate, today, gzip_executable):
    folder = DATA / "source" / candidate.key
    folder.mkdir(parents=True, exist_ok=True)
    date_file = folder / "retrieval_dates.json"
    dates = json.loads(date_file.read_text(encoding="utf-8")) if date_file.exists() else {}
    metadata_url = f"{UCI}/api/dataset?id={candidate.uci_id}"
    metadata_bytes = cached_download(folder, "uci_metadata.json", metadata_url, dates, today)
    metadata = json.loads(metadata_bytes)["data"]
    page = metadata["repository_url"]
    page_content = cached_download(folder, "uci_page.html", page, dates, today)
    if b"https://creativecommons.org/licenses/by/4.0/" not in page_content:
        raise ValueError(f"{candidate.key}: UCI page did not confirm CC BY 4.0")

    if candidate.syntax == "compress":
        filename = candidate.member
        url = f"{UCI}/ml/machine-learning-databases/waveform/waveform-%2Bnoise.data.Z"
        archive = source = cached_download(folder, filename, url, dates, today)
    else:
        filename = "uci_original.zip"
        slug = page.rsplit("/", 1)[-1]
        url = f"{UCI}/static/public/{candidate.uci_id}/{slug}.zip"
        archive = cached_download(folder, filename, url, dates, today)
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            source = bundle.read(candidate.member)

    features, kinds, rows, inventory = adapt(candidate, source, metadata, gzip_executable)
    if candidate.selected:
        normalized = DATA / "normalized" / candidate.key
        normalized.mkdir(parents=True, exist_ok=True)
        (normalized / "schema.tsv").write_text("".join(f"{name}\t{kind}\n" for name, kind in zip(features, kinds)),
                                               encoding="utf-8", newline="\n")
        with (normalized / "rows.tsv").open("w", encoding="utf-8", newline="\n") as destination:
            for row in rows:
                destination.write("\t".join(map(str, row)) + "\n")
    return {"key": candidate.key, "dataset": metadata["name"], "uci_id": candidate.uci_id, "uci_page": page,
            "license": "CC BY 4.0", "source_url": url, "original_member": candidate.member,
            "retrieved_on": dates[filename], "download_sha256": sha256(archive), "member_sha256": sha256(source),
            "selection": "selected" if candidate.selected else "rejected", "selection_reason": candidate.reason, **inventory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[c.key for c in CANDIDATES], help="Download only one benchmark")
    parser.add_argument("--retrieval-date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--gzip", default="gzip", help="gzip executable with Unix .Z decompression support")
    args = parser.parse_args()
    candidates = [c for c in CANDIDATES if args.dataset is None or c.key == args.dataset]
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda candidate: prepare(candidate, args.retrieval_date.isoformat(), args.gzip), candidates))
    with (DATA / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["key"], row["selection"], row["rows_before_cleaning"], row["raw_features"],
              row["width_upper_bound_from_raw_cardinalities"], row["missing_feature_cells"], row["duplicate_rows"],
              row["conflicting_predictor_groups"])


if __name__ == "__main__":
    main()
