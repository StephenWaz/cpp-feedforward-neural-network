"""Train and evaluate a scikit-learn classifier on prepared data."""

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from time import perf_counter
import warnings

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


# Read the peak working set of the current Windows process and convert it to MiB.
def peak_mib():
    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD),
                    ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                    ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
                    ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
                    ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]

    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get_memory.restype = wintypes.BOOL
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if not get_memory(get_process(), ctypes.byref(counters), counters.size):
        raise OSError("could not read process working set")
    return counters.peak_working_set / (1024 ** 2)


# Keep the estimator settings in one place, including the tree's seed.
def configuration(classifier, seed):
    configurations = {
        "tree": dict(criterion="gini", splitter="best", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                     min_weight_fraction_leaf=0, max_features=None, random_state=40000 + seed, max_leaf_nodes=None,
                     min_impurity_decrease=0, class_weight=None, ccp_alpha=0, monotonic_cst=None),
        "knn": dict(n_neighbors=5, weights="uniform", algorithm="brute", metric="euclidean", p=2, leaf_size=30,
                    metric_params=None, n_jobs=1),
        "logistic": dict(penalty="l2", dual=False, tol=1e-4, C=1.0, fit_intercept=True, intercept_scaling=1.0,
                         class_weight=None, random_state=None, solver="lbfgs", max_iter=1000, verbose=0,
                         warm_start=False, n_jobs=None, l1_ratio=None),
    }
    return configurations[classifier]


def run(classifier, train_path, test_path, params):
    if any(os.environ.get(name) != "1" for name in THREAD_VARIABLES):
        raise ValueError("thread limits must be set before this process imports numerical libraries")
    import numpy as np
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from threadpoolctl import threadpool_info, threadpool_limits

    if sklearn.__version__ != "1.7.2":
        raise ValueError(f"expected scikit-learn 1.7.2, found {sklearn.__version__}")
    # Read prepared numeric features and labels from the last column in each file.
    train, test = (np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2) for path in (train_path, test_path))
    if train.shape[1] != test.shape[1] or train.shape[1] < 2 or not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("invalid prepared train or test matrix")
    x_train, y_train = np.ascontiguousarray(train[:, :-1]), train[:, -1].astype(np.int64)
    x_test, y_test = np.ascontiguousarray(test[:, :-1]), test[:, -1].astype(np.int64)
    if not np.array_equal(train[:, -1], y_train) or not np.array_equal(test[:, -1], y_test):
        raise ValueError("nonintegral class index")
    del train, test
    classes = np.unique(y_train)
    if classes.size < 2 or not np.array_equal(classes, np.arange(classes.size)) or not np.isin(y_test, classes).all():
        raise ValueError("invalid label space")
    # Select the estimator without changing the order of the input rows.
    estimator = {"tree": DecisionTreeClassifier, "knn": KNeighborsClassifier, "logistic": LogisticRegression}[classifier]

    # Time construction and fitting, then time prediction separately. Input loading and result formatting are outside both timers.
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = perf_counter()
        model = estimator(**params)
        model.fit(x_train, y_train)
        train_s = perf_counter() - start
        start = perf_counter()
        predicted = model.predict(x_test)
        pred_s = perf_counter() - start
        pools = [(item["internal_api"], item["num_threads"]) for item in threadpool_info()]
    if predicted.shape != y_test.shape or not np.isin(predicted, classes).all() or not pools or any(n != 1 for _, n in pools):
        raise ValueError("external worker returned invalid classes, shape or thread counts")

    # Build confusion counts with actual classes as rows and predictions as columns.
    confusion = np.bincount(y_test * classes.size + predicted, minlength=classes.size ** 2)
    if classifier == "tree":
        state = tuple(getattr(model.tree_, name) for name in
                      ("children_left", "children_right", "feature", "threshold", "value"))
    elif classifier == "logistic":
        state = (model.coef_, model.intercept_, model.n_iter_)
    else:
        # Brute-force KNN retains the training rows and labels in input order.
        state = (x_train, y_train)
    # Fingerprint the fitted model or retained training data for comparisons across equivalent runs.
    fingerprint = hashlib.sha256()
    for array in (*state, model.classes_):
        fingerprint.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    accuracy = float(np.count_nonzero(y_test == predicted) / y_test.size)
    # Report process memory after evaluation, before serializing the results.
    peak = peak_mib()
    return {"training_s": train_s, "prediction_s": pred_s, "algorithm_s": train_s + pred_s, "peak_mib": peak,
            "pid": os.getpid(), "test_rows": y_test.size, "train_rows": y_train.size, "input_width": x_train.shape[1],
            "classes": classes.size, "parameter_fingerprint": fingerprint.hexdigest(), "accuracy": accuracy,
            "confusion": confusion.tolist(), "predictions": predicted.tolist(), "thread_pools": pools,
            "warnings": [f"{item.category.__name__}: {item.message}" for item in caught]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classifier", choices=("tree", "knn", "logistic"))
    parser.add_argument("train")
    parser.add_argument("test")
    parser.add_argument("configuration", type=json.loads)
    options = parser.parse_args()
    # Emit a single JSON result with timings, memory, predictions, and confusion counts.
    print(json.dumps(run(options.classifier, options.train, options.test, options.configuration), allow_nan=False))
