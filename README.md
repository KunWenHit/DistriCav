# DistriCav

**Co-Learning Neighborhood Distributions and Cavity Beliefs for Graph Anomaly Detection**

DistriCav estimates node anomaly risk from two views of an attributed graph. One encoder describes how a node differs from its neighbors. The other compares uniform and similarity-weighted neighborhood predictions and subtracts immediate returns from two-hop messages. During training each view provides a detached target for the other. A gate combines their predictions for each node.

[中文论文与实验表格](docs/DistriCav.docx) · [Model and evaluation](docs/protocol.md) · [Data preparation](docs/data.md) · [Ablations](docs/ablations.md)

## Test results

Each cell gives the mean ± sample standard deviation in percent over three initialization seeds on one fixed stratified split per labeling budget.

| Dataset | Training labels | AUROC | Macro-F1 |
| :--- | ---: | ---: | ---: |
| YelpChi | 40% | 97.33 ± 0.06 | 89.56 ± 0.22 |
| Amazon | 40% | 98.68 ± 0.05 | 93.37 ± 0.32 |
| T-Finance | 40% | 97.59 ± 0.12 | 93.08 ± 0.11 |
| YelpChi | 1% | 87.05 ± 0.54 | 74.01 ± 0.44 |
| Amazon | 1% | 93.03 ± 0.41 | 91.14 ± 0.40 |
| T-Finance | 1% | 96.96 ± 0.08 | 91.91 ± 0.22 |

[40% comparison](results/benchmark_40.md) · [1% comparison](results/benchmark_1.md) · [Per-seed scores](results/per_seed.csv) · [Mean and deviation](results/ablation.csv) · [Paired differences](results/paired_differences.csv)

Bidirectional alignment improved Macro-F1 in all 18 matched comparisons against joint prediction alone, averaging **1.90 percentage points**. The effect of neighborhood weighting varied. The cavity branch outperformed uniform propagation on YelpChi by 2.06 and 2.31 points at 40% and 1% supervision. Uniform propagation led by 0.34 and 0.23 points on T-Finance. The [ablation analysis](docs/ablations.md) separates these questions.

## Run the code

Use Python 3.10 or later in a dedicated environment. Run commands from the repository root. The CPU tests construct small graphs and verify the result tables without downloading data.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
```

To repeat an experiment, first follow [Data preparation](docs/data.md). Keep raw labels and the scoring directory separate from the training environment. The repository contains source code, input digests and aggregate measurements. Datasets, node-level predictions and trained parameters are excluded.

```bash
python -m districav.train --dataset Amazon --percent 1 --seed 952252 --device cpu
```

For the CUDA execution path, build the row-wise aggregation kernel with the CUDA toolkit on Linux. The benchmark used PyTorch 2.6 and CUDA 12.6. Run one dataset and labeling budget at a time.

```bash
nvcc -O3 --shared -Xcompiler -fPIC districav/aggregate.cu -o districav/aggregate.so
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m districav.train --dataset YelpChi --percent 40 --device cuda
```

Omitting `--seed` runs the three published seeds. The default method is `districav`. Select `--method all` to run all eight methods, including the complete model. Existing run directories are protected against accidental replacement. Use `--output` to choose another destination.

The [inference and scoring commands](docs/protocol.md#inference-and-scoring) use a threshold selected on validation. The two processes can run on separate machines. See [reproducibility checks](docs/protocol.md#reproducibility-checks) for what was verified during publication.
