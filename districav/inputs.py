"""Training and inference use the same fitted neighborhood statistics."""

from pathlib import Path
from types import SimpleNamespace
import torch
from .features import distribution_features
from .kernels import build_kernels, Neighborhoods
from .distribution import neighborhood_contrasts
from .data import SharedGraph, Scope


def build_inputs(scope, device):
    features = distribution_features(scope)
    kernels = build_kernels(scope)
    graph = Neighborhoods(kernels, device)
    x = torch.tensor(scope.graph.x, device=device)
    rank = kernels["q_rank"].to(device)
    ids = torch.tensor(scope.train_ids, dtype=torch.long, device=device)
    train_mask = torch.zeros(len(x), device=device)
    train_mask[ids] = 1
    minority = min(int(scope.train_y.sum()), len(ids) - int(scope.train_y.sum()))
    return SimpleNamespace(
        kernels=graph,
        x=x,
        train_mask=train_mask,
        node_input=torch.cat([kernels["x_scaled"].to(device), rank, x], 1),
        own=features["own"].to(device),
        slots=features["slots"].to(device),
        moments=features["m_full"].to(device),
        contrasts=neighborhood_contrasts(rank, graph),
        train_ids=ids,
        unlabeled=torch.where(train_mask == 0)[0],
        prior=float(scope.train_y.mean()),
        anchor_strength=minority / (minority + 16),
    )


def load_scope(root, dataset, percent):
    return Scope(SharedGraph(dataset, Path(root)), str(percent))
