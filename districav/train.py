"""Fit on training labels and select the epoch and decision threshold on validation."""

import argparse
from pathlib import Path
import os
import random
import json
import numpy as np
import torch
from .data import SPEC, SEEDS
from .inputs import build_inputs, load_scope
from .metrics import eval_prob_metrics
from .model import METHODS, DistriCav
from .optimization import weighted_ce_sum, build_optimizer, normalize, kl


def configure():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)


def reseed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def probability(logits):
    return torch.stack([torch.zeros_like(logits), logits], 1).softmax(1)[:, 1]


def guidance(method, s, r):
    if method.divergence == "kl":
        to_graph = 0.5 * kl(r, s)
        to_distribution = 0.5 * kl(s, r)
    else:
        a, wa = normalize(s)
        b, wb = normalize(r)
        to_graph = 0.5 * wa * (b - a.detach()).square().mean()
        to_distribution = 0.5 * wb * (a - b.detach()).square().mean()
    return (to_graph if method.teach_graph else to_graph * 0) + (
        to_distribution if method.teach_distribution else to_distribution * 0
    )


def objective(model, x, labels, weights, seed, epoch):
    def ce(values, target):
        return weighted_ce_sum(values, target, weights) / weights[target].sum().clamp_min(1e-6)

    idx = x.train_ids
    s, read = model.encode(x)
    if read is None:
        return ce(s[idx], labels)
    valid = x.kernels.has_any[idx]
    r, cues = read(idx)
    z, _, gate = model.fuse(s[idx], r, valid, cues, return_raw=True)
    supervised = (
        ce(z, labels)
        + 0.5 * (ce(s[idx], labels) + ce(r[valid], labels[valid]))
        + 0.05 * gate.square().mean()
    )
    # Keep the same sample and RMS update even when both directions are disabled.
    rng = torch.Generator(device=s.device).manual_seed(1000000007 + epoch + 10000 * seed)
    sample = x.unlabeled[torch.randperm(len(x.unlabeled), generator=rng, device=s.device)[:4096]]
    use = sample[x.kernels.has_any[sample]]
    if len(use) < 2:
        raise ValueError("Guidance requires two connected nodes outside the training set")
    graph, _ = read(use)
    model.update_logit_rms(s[use], graph)
    scale = 0.25 * min(1, max(0, (epoch - 10) / 30))
    return supervised + scale * guidance(model.method, s[use], graph)


def fit(scope, inputs, method, seed, epochs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    device = inputs.x.device
    labels = torch.tensor(scope.train_y, dtype=torch.long, device=device)
    weights = torch.tensor([1.0, scope.pos_weight], device=device, dtype=torch.float32)
    validation = torch.tensor(scope.val_ids, dtype=torch.long, device=device)
    reseed(seed)
    model = DistriCav(inputs.x.shape[1], inputs.kernels.num_rels, seed, method).to(device)
    optimizer = build_optimizer(model)
    selection = None
    with (out / "history.jsonl").open("w", encoding="utf8") as log:
        for epoch in range(1, epochs + 1):
            model.train()
            reseed(seed * 1013 + 2 * epoch)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, inputs, labels, weights, seed, epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is non-finite at epoch {epoch}")
            loss.backward()
            # Validation observes the current parameters and updated score buffers before AdamW.
            model.eval()
            reseed(seed * 1013 + 2 * epoch + 1)
            with torch.no_grad():
                p = probability(model(inputs, validation)).cpu().numpy()
                metrics = eval_prob_metrics(p, scope.val_y)
            row = dict(epoch=epoch, loss=float(loss.detach()), **metrics)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if selection is None or metrics["Macro_F1"] > selection["Macro_F1"]:
                selection = row
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            optimizer.step()
    config = dict(
        dataset=scope.graph.ds,
        percent=scope.budget,
        seed=seed,
        method=method,
        epochs=epochs,
        split=scope.info["train_val_sha256"],
        selection=selection,
    )
    torch.save(dict(config=config, state=state), out / "model.pt")
    (out / "validation.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--dataset", choices=SPEC, required=True)
    parser.add_argument("--percent", choices=("1", "40"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--method", choices=[*METHODS, "all"], default="districav")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    configure()
    scope = load_scope(args.data, args.dataset, args.percent)
    inputs = build_inputs(scope, args.device)
    for method in METHODS if args.method == "all" else [args.method]:
        for seed in [args.seed] if args.seed is not None else SEEDS:
            dest = args.output / args.dataset / args.percent / method / str(seed)
            print(fit(scope, inputs, method, seed, 500, dest), flush=True)


if __name__ == "__main__":
    main()
