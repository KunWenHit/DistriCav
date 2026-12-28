# Reconstructing the benchmark inputs

Use the original node order and the original public releases. The [DGL FraudDataset loader](https://github.com/dmlc/dgl/blob/master/python/dgl/data/fraud.py) documents the Amazon and YelpChi file layout. The [BWGNN repository](https://github.com/squareRoot3/Rethinking-Anomaly-Detection) and [EOGFD repository](https://github.com/BERA-wx/EOGFD) describe the benchmark sources. Obtain the data under their applicable terms. No dataset is bundled.

The graph preparation code reads features and edges. The split utility is a separate custodian operation. Provide the training environment with only the prepared graph and the training/validation partitions. The [input manifest](../districav/inputs.json) records graph hashes, split membership digests and counts.

## Graph arrays

Start with a MATLAB file for Amazon or YelpChi. The example below uses Amazon. Run the commands from the repository root.

```bash
python -m districav.extract --dataset Amazon --raw raw/Amazon.mat --out inputs/Amazon
python -m districav.pack --dataset Amazon --source inputs/Amazon --data data
g++ -O3 -shared -fPIC -fopenmp districav/role.cpp -o role.so
python -m districav.prepare --dataset Amazon --data data --library role.so
```

For YelpChi substitute `YelpChi` and the corresponding MATLAB path. For T-Finance use the official DGL file with `--dataset T-Finance --raw raw/tfinance`. The optional DGL reader needs an environment with DGL installed. Use `--feature-key` to select the raw node feature field if it is named `feat` or `features`. The extractor uses the graph edge order and node features. Its MATLAB reader requests only the named feature and relation variables.

You may also skip extraction and supply the arrays directly. The inputs are a contiguous float32 `x.npy` and integer arrays of shape (2, E), with source first and receiver second. Name each arc file after the corresponding relation.

| Dataset | Nodes | Attributes | Relation files in bit order |
| --- | ---: | ---: | --- |
| Amazon | 11,944 | 25 | net_upu.npy, net_usu.npy, net_uvu.npy |
| YelpChi | 45,954 | 32 | net_rsr.npy, net_rtr.npy, net_rur.npy |
| T-Finance | 39,357 | 10 | edge.npy |

Packing removes self-loops, combines duplicate arcs by bitwise union and sorts by receiver and source. Each applicable relation contributes to the corresponding relation statistics. A single relation uses a zero bit mask.

Graph preparation groups arcs by projected attribute distance, log-degree differences and an eight-signature MinHash estimate of common neighbors. This is a transductive, label-free operation over the full graph. The first 16 role features describe second-neighborhood structure. The remaining eight summarize log degree, group proportions, relation proportions and group entropy. MinHash uses the original node indices. The registered graph hashes therefore depend on ordering and numerical preprocessing. The split-dependent rank and role transformations are fitted only on training nodes.

The graph files are `x.npy`, `edges.npy`, `ptr.npy`, `degree.npy`, `types.npy`, `groups.npy` and `roles.npy` under `data/<dataset>/`. Existing matching arrays can be reused. If a digest fails, check node order, relation order, dtype and the original release. A candidate file that fails verification is not used for training.

## Partitions

On a separate data-preparation host, export the binary labels to one NumPy vector in original node order. Retain all node positions including the ineligible Amazon prefix. For example, a MATLAB file with a `label` field can be converted as follows.

```python
import numpy as np
from scipy.io import loadmat

labels = loadmat("raw/Amazon.mat", variable_names=["label"])["label"]
np.save("raw/labels.npy", np.asarray(labels).reshape(-1), allow_pickle=False)
```

Run the stratified split once per dataset. Supply separate training and scoring roots.

```bash
python -m districav.split --dataset Amazon --labels raw/labels.npy --data data --holdout holdout
```

The training files are `data/Amazon/40/train_val.npz` and `data/Amazon/1/train_val.npz`. They contain the four sorted int64 arrays `train_ids`, `train_y`, `val_ids` and `val_y`. The corresponding scoring files live under `holdout/Amazon/<percent>/labels.npz` and contain only `ids` and `labels`. Keep the scoring files and the original full labels off the training host.

If the four training and validation arrays are already available as separate NumPy files under `inputs/Amazon/1/`, the following command rebuilds only that training partition.

```bash
python -m districav.pack --dataset Amazon --source inputs/Amazon --data data --split-only 1
```

The manifest retains the original archive checksum for provenance. The loader separately verifies the ordered array contents, types, lengths and membership. This permits different ZIP compression of identical arrays. All six original training and validation partitions passed the content check after repacking. Graph preprocessing from independently downloaded copies was not rerun as part of packaging.
