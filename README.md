# C++ Feedforward Neural Network

This C++17 project builds a feedforward neural network for supervised classification. The model learns its weights and biases through backpropagation and was evaluated against Decision Tree, K-Nearest Neighbors, and Logistic Regression on 11 UCI datasets.

## Implementation

The network has one fully connected hidden layer and one output unit per class. Each layer computes weighted sums with biases and applies a sigmoid. Training uses half squared-error against one-hot targets. Backpropagation computes output-layer errors, passes them back through the weights, and accumulates gradients across each mini-batch. Gradient descent updates the parameters using the mean batch gradient. Prediction is one forward pass followed by the index of the highest output score.

Start with [the network](src/neural_network.cpp) and [the training loop](src/training.cpp). The C++ tests cover a worked numerical example, finite differences, XOR, partial batches, reproducible training, and preprocessing leakage.

## Experiments

The benchmark used approximately 70/30 stratified train/test splits with seeds 327, 1327, and 2327. Identical predictor profiles stayed together, and preprocessing was fitted on training rows. All four classifiers received the same prepared inputs. The baseline FNN used 16 hidden units, learning rate 0.3, batches of 16, and 200 epochs. Separate sensitivity studies varied hidden width, learning rate, and epoch count.

Accuracy was calculated on the held-out rows. Algorithm time combines fitting and prediction. Peak working set measures the entire process, including runtime and libraries. [Dataset sources](docs/DATASETS.md) · [Measurement details and result files](docs/EXPERIMENTS.md)

## Results

| Classifier | Mean test accuracy across 11 datasets | MAGIC test accuracy | Waveform v2 test accuracy |
| --- | ---: | ---: | ---: |
| FNN | 93.68% | 86.34% | 84.99% |
| Decision Tree | 90.08% | 81.53% | 74.42% |
| K-Nearest Neighbors | 90.96% | 83.45% | 77.66% |
| Logistic Regression | 93.11% | 79.29% | 87.03% |

Each dataset has equal weight in the overall mean. The FNN led on Voting Records, Dry Bean, and MAGIC and shared the lead on Mushroom. Its largest advantage over Logistic Regression was **7.04 percentage points on MAGIC**, calculated from the unrounded results. Logistic Regression was more accurate on Waveform v2. [Complete benchmark results](results/benchmark.csv)

![Held-out classification accuracy for all four models across 11 datasets](docs/figures/classifier_accuracy.png)

The FNN had the longest combined fitting and prediction time on these runs. Its peak working set was lower, in part because the external classifiers ran in Python and loaded additional libraries. [Peak process memory by dataset](docs/figures/classifier_memory.png)

![Combined fitting and prediction time for all four models, shown on a logarithmic scale](docs/figures/classifier_runtime.png)

On Waveform v2, median training loss fell between epochs 50 and 400 while held-out loss rose and mean test accuracy declined by 2.07 points. The full-size scaling points came from an earlier measurement period. That limits what the observed timing jumps say about how training time grows. [Scaling figure](docs/figures/scalability_runtime.png)

![Waveform training and held-out losses across measured checkpoints](docs/figures/waveform_loss.png)

## Build and run

The commands below use Windows PowerShell, CMake 3.16 or later, and Visual Studio 2022 with the Desktop development with C++ workload. The core FNN and tests require only the C++17 standard library.

```powershell
cmake -S . -B build -G 'Visual Studio 17 2022' -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\train_fnn.exe examples/iris/train.csv examples/iris/test.csv 16 0.3 16 200 10327 20327 --benchmark
```

The Iris example reports **42 of 45 correct (93.33%)**. The six numbers give the hidden width, learning rate, batch size, epochs, initialization seed, and shuffle seed. Input CSVs use numeric feature columns `x0,x1,…` followed by a zero-based integer `label`. Both splits must have the same feature width.

For the Python comparison adapter, use Windows x64 CPython 3.13.14 and the pinned dependencies. This command compares all four classifiers on the included Iris split and prints one line per model.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe scripts/compare.py
```

The [data guide](docs/DATASETS.md) has download and preparation steps for the other benchmarks. The [experiment notes](docs/EXPERIMENTS.md) explain how to regenerate the figures from the stored results.

## Academic context

Stephen Wasylenko completed this undergraduate Computer Engineering project at Stony Brook University in December 2026. ChatGPT and Gemini assisted with understanding the math, implementation, testing, benchmark analysis, and report preparation. Codex assisted with preparing and verifying this portfolio version. The comparison models use scikit-learn. The prepared Iris example is distributed with [UCI attribution](examples/iris/ATTRIBUTION.txt).
