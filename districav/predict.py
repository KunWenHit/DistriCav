"""Write scores for the held-out IDs without opening their labels."""

import argparse
from pathlib import Path
import torch
import numpy as np
from .data import check
from .model import DistriCav
from .inputs import load_scope, build_inputs
from .train import configure, probability
from .metrics import eval_prob_metrics


@torch.no_grad()
def predict(scope, x, checkpoint):
    cfg = checkpoint["config"]
    validate = cfg["selection"]
    check(
        cfg["dataset"] == scope.graph.ds
        and cfg["percent"] == scope.budget
        and cfg["split"] == scope.info["train_val_sha256"],
        "Checkpoint and data do not match",
    )
    device = x.x.device
    model = DistriCav(x.x.shape[1], x.kernels.num_rels, cfg["seed"], cfg["method"]).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval()

    def read(ids):
        return (
            probability(model(x, torch.tensor(ids, dtype=torch.long, device=device))).cpu().numpy()
        )

    val = eval_prob_metrics(read(scope.val_ids), scope.val_y)
    check(all(abs(validate[k] - v) < 1e-6 for k, v in val.items()), "Validation replay mismatch")
    ids = np.arange(3305 if scope.graph.ds == "Amazon" else 0, len(scope.graph.x))
    ids = np.setdiff1d(ids, np.r_[scope.train_ids, scope.val_ids]).astype("i8")
    return dict(ids=ids, probabilities=read(ids), threshold=validate["threshold"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    configure()
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    scope = load_scope(args.data, cfg["dataset"], cfg["percent"])
    result = predict(scope, build_inputs(scope, args.device), checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **result)


if __name__ == "__main__":
    main()
