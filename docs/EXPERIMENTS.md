# Experiment notes

The main benchmark used 11 datasets, four classifiers, and three split seeds for 132 distinct evaluations. Twelve cases had three process measurements, bringing the main benchmark to 156 processes. Accuracy counts each split once. The resource summaries take a median across the three split-level results. When a split was timed three times, its representative time and peak working set are the respective medians. Algorithm time is the median of run-level training plus prediction times.

The native C++ FNN used an optimized MSVC x64 Release build. Decision Tree (unpruned Gini), KNN (five neighbors, uniform weights, brute-force Euclidean search), and Logistic Regression (L2 regularization, C=1, L-BFGS) used the same prepared matrices with scikit-learn 1.7.2. Process measurements were sequential and single-threaded on Windows. Algorithm time excludes file loading, preprocessing, language startup, and serialization.

| File | Contents |
| --- | --- |
| [benchmark.csv](../results/benchmark.csv) | Unrounded main results by dataset and classifier, including individual split accuracies and resource summaries |
| [parameter_sensitivity.csv](../results/parameter_sensitivity.csv) | Width, rate, and epoch results for Iris, Car Evaluation, and Waveform v2, including the shared baseline |
| [waveform_checkpoints.csv](../results/waveform_checkpoints.csv) | Saved loss and accuracy fields for three continuous 400-epoch Waveform runs. Held-out metrics were recorded only at epochs 50 and 400. |
| [scaling.csv](../results/scaling.csv) | Training-set size, time, memory, and accuracy for MAGIC and Dry Bean with a fixed holdout per dataset. The full-size observations were reused from the earlier benchmark. |

To recreate the five plots from the stored results:

```powershell
python -m venv .venv-plots
& .\.venv-plots\Scripts\python.exe -m pip install -r requirements-plots.txt
& .\.venv-plots\Scripts\python.exe scripts/plot_results.py
```

The repository includes the verified result summaries and a runnable single-split comparison. The coursework campaign runner and complete prediction archive are separate. Fresh measurements depend on hardware, system load, compiler, and Python runtime. The three test splits intersect in source rows, so their variability is descriptive.
