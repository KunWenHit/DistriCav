"""Offline evaluation of precomputed probabilities at a fixed validation threshold."""

from pathlib import Path
import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from .data import check


def evaluate(ids, probabilities, threshold, label_ids, y):
    p = np.asarray(probabilities, dtype=np.float64)
    check(
        ids.ndim == 1
        and ids.shape == y.shape == p.shape
        and np.array_equal(ids, label_ids)
        and np.all(np.diff(ids) > 0),
        "IDs must match exactly and be sorted and unique",
    )
    check(
        0 < float(threshold) < 1 and np.all((p >= 0) & (p <= 1)),
        "Invalid threshold or probabilities",
    )
    check(np.array_equal(np.unique(y), [0, 1]), "Expected both classes")
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "Macro-F1": float(f1_score(y, p > threshold, average="macro")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (
        np.load(args.predictions, allow_pickle=False) as p,
        np.load(args.labels, allow_pickle=False) as y,
    ):
        values = evaluate(p["ids"], p["probabilities"], p["threshold"], y["ids"], y["labels"])
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(values, indent=2), file=f)


if __name__ == "__main__":
    main()
