# Datasets

The benchmark datasets come from the UCI Machine Learning Repository. The official pages provide source downloads, attribution, and license information. Only the prepared [Iris example](../examples/iris/ATTRIBUTION.txt) is bundled.

| Key | UCI dataset |
| --- | --- |
| `iris` | [Iris](https://archive.ics.uci.edu/dataset/53/iris) |
| `wine` | [Wine](https://archive.ics.uci.edu/dataset/109/wine) |
| `wdbc` | [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |
| `votes` | [Congressional Voting Records](https://archive.ics.uci.edu/dataset/105/congressional+voting+records) |
| `car` | [Car Evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation) |
| `mushroom` | [Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom) |
| `credit` | [Credit Approval](https://archive.ics.uci.edu/dataset/27/credit+approval) |
| `dry_bean` | [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) |
| `magic` | [MAGIC Gamma Telescope](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) |
| `banknote` | [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) |
| `waveform` | [Waveform Database Generator (Version 2)](https://archive.ics.uci.edu/dataset/108/waveform+database+generator+version+2) |

## Download and prepare

The downloader uses the Python standard library and downloads from UCI. Use `--dataset` for one benchmark or omit it for all 11. For Waveform, put GNU gzip with Unix `.Z` support on PATH or supply its executable with `--gzip`. Download and member hashes from the original benchmark are in [datasets.csv](datasets.csv).

From the repository root after building with the commands in the README:

```powershell
python scripts/prepare_datasets.py --dataset iris
.\build\Release\prepare_dataset.exe data/normalized/iris data/encoded/iris/327 327
.\build\Release\train_fnn.exe data/encoded/iris/327/train.csv data/encoded/iris/327/test.csv 16 0.3 16 200 10327 20327 --benchmark
```

For the other outer splits, use seed 1327 or 2327 when preparing the data and add the selected seed to 10000 for initialization and 20000 for shuffling. Use a separate output directory for each split. Run `scripts/compare.py --split <directory> --seed <seed>` with the comparison dependencies to evaluate all four models on that split.

Preparation fits numeric imputation and standardization, categorical vocabularies, and label indices on training rows. The prepared CSVs and source archives are written under the ignored `data/` directory.
