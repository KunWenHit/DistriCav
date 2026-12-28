"""Extract a benchmark graph without using any labels as graph features."""

import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.sparse import csr_matrix, issparse
from .data import SPEC, check


def extract_mat(path, relations):
    # Request only feature and relation variables from the MATLAB file.
    fields = loadmat(path, variable_names=["features", *relations])
    features = fields["features"]
    if issparse(features):
        features = features.toarray()
    yield "x", np.ascontiguousarray(features, dtype=np.float32)
    for name in relations:
        adj = csr_matrix(fields.pop(name))
        adj.eliminate_zeros()
        target, source = adj.nonzero()
        yield name, np.stack([source, target]).astype(np.int64)


def extract_finance(path, feature_key):
    import dgl

    graph = dgl.load_graphs(str(path), [0])[0][0]
    check(feature_key in ("feature", "feat", "features"), "Use the node feature field")
    yield "x", np.ascontiguousarray(graph.ndata[feature_key].cpu().numpy(), dtype=np.float32)
    source, target = graph.edges(order="eid")
    yield "edge", np.stack([source.cpu().numpy(), target.cpu().numpy()]).astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SPEC, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feature-key", default="feature")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    n, f, relations = SPEC[args.dataset]
    iterator = (
        extract_finance(args.raw, args.feature_key)
        if args.dataset == "T-Finance"
        else extract_mat(args.raw, relations)
    )
    for key, array in iterator:
        if key == "x":
            check(array.shape == (n, f) and np.isfinite(array).all(), "Wrong feature matrix")
        np.save(args.out / (key + ".npy"), array, allow_pickle=False)


if __name__ == "__main__":
    main()
