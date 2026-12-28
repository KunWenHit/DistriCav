"""Custodian-side stratified split. Keep the holdout directory outside the training tree."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from .data import split_digest, SPEC, REFERENCE, check, array_hash


def stratify(eligible, y, fraction):
    train, rest, ty, ry = train_test_split(
        eligible, y, train_size=fraction, stratify=y, random_state=2
    )
    val, test, vy, hy = train_test_split(rest, ry, test_size=0.67, stratify=ry, random_state=2)

    def ordered(ids, labels):
        order = np.argsort(ids)
        return ids[order].astype("i8"), labels[order].astype("i8")

    return ordered(train, ty), ordered(val, vy), ordered(test, hy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SPEC)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--holdout", required=True, type=Path)
    args = parser.parse_args()
    root = args.data.resolve()
    holdout = args.holdout.resolve()
    check(
        root != holdout and root not in holdout.parents and holdout not in root.parents,
        "Use separate training and scoring directories",
    )
    n = SPEC[args.dataset][0]
    labels = np.load(args.labels, allow_pickle=False).reshape(-1)
    check(len(labels) == n, "Unexpected label count")
    eligible = np.arange(3305 if args.dataset == "Amazon" else 0, n, dtype=np.int64)
    check(np.isin(labels[eligible], [0, 1]).all(), "Expected binary labels")
    for r in REFERENCE["splits"]:
        if r["dataset"] != args.dataset:
            continue
        folder = Path(args.dataset) / r["budget"]
        (t, ty), (v, vy), (h, hy) = stratify(eligible, labels[eligible], r["fraction"])
        check(
            array_hash(t) == r["train_ids_sha256"] and array_hash(v) == r["val_ids_sha256"],
            "Unexpected partition",
        )
        data_path = root / folder / "train_val.npz"
        score_path = holdout / folder / "labels.npz"
        for path in [data_path, score_path]:
            path.parent.mkdir(parents=True, exist_ok=True)
            check(not path.exists(), f"Refusing to overwrite {path}")
        tmp = data_path.with_suffix(".candidate.npz")
        np.savez_compressed(tmp, train_ids=t, train_y=ty, val_ids=v, val_y=vy)
        check(
            split_digest(tmp) == r["content_sha256"],
            "Training archive differs from registered input",
        )
        tmp.replace(data_path)
        np.savez_compressed(score_path, ids=h, labels=hy)


if __name__ == "__main__":
    main()
