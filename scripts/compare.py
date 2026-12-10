"""Compare the four classifiers on one prepared train/test split on Windows."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from external_benchmark import THREAD_VARIABLES, configuration


ROOT = Path(__file__).resolve().parents[1]
ADAPTER = Path(__file__).with_name("external_benchmark.py")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fnn", type=Path, default=ROOT / "build/Release/train_fnn.exe")
    parser.add_argument("--split", type=Path, default=ROOT / "examples/iris")
    parser.add_argument("--seed", type=int, default=327)
    options = parser.parse_args()
    train, test = (str(options.split.resolve() / name) for name in ("train.csv", "test.csv"))
    args = [str(options.fnn.resolve()), train, test, "16", "0.3", "16", "200",
            str(10000 + options.seed), str(20000 + options.seed), "--benchmark"]
    fnn = next(csv.DictReader(subprocess.check_output(args, text=True).splitlines()))
    measurements = [("FNN", fnn)]
    limits = {**os.environ, **dict.fromkeys(THREAD_VARIABLES, "1")}
    for key, label in (("tree", "Decision Tree"), ("knn", "K-Nearest Neighbors"),
                       ("logistic", "Logistic Regression")):
        call = [sys.executable, str(ADAPTER), key, train, test,
                json.dumps(configuration(key, options.seed))]
        result = json.loads(subprocess.check_output(call, env=limits, text=True))
        measurements.append((label, result))

    print(f"{'Classifier':<23} {'Accuracy':>9} {'Fit (ms)':>10} {'Predict (ms)':>13} {'Peak MiB':>9}")
    for label, result in measurements:
        print(f"{label:<23} {float(result['accuracy']):>9.2%} "
              f"{1000 * float(result['training_s']):>10.3f} "
              f"{1000 * float(result['prediction_s']):>13.3f} {float(result['peak_mib']):>9.2f}")


if __name__ == "__main__":
    run()
