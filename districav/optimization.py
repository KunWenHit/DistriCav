"""AdamW parameter groups and supervised classification loss."""

import torch
from torch.nn import functional as F


def build_optimizer(net):
    p_d_core, p_d_sr, p_d_coh, p_graph = [], [], [], []
    for nm, p in net.named_parameters():
        if nm.startswith("distribution.base.peer.") or nm.startswith("distribution.base.context."):
            p_d_core.append(p)
        elif nm.startswith("distribution.base."):
            p_d_sr.append(p)
        elif nm.startswith("distribution."):
            p_d_coh.append(p)
        else:
            p_graph.append(p)
    groups = []
    if p_d_core:
        groups.append({"params": p_d_core, "lr": 0.01, "weight_decay": 0.0})
    if p_d_sr:
        groups.append({"params": p_d_sr, "lr": 0.008, "weight_decay": 1e-3})
    if p_d_coh:
        groups.append({"params": p_d_coh, "lr": 3e-3, "weight_decay": 3e-3})
    if p_graph:
        groups.append({"params": p_graph, "lr": 6e-3, "weight_decay": 1e-3})
    return torch.optim.AdamW(groups)


def weighted_ce_sum(logit, y_long, weight):
    logits2 = torch.stack([torch.zeros_like(logit), logit], dim=1)
    return F.cross_entropy(logits2, y_long, weight=weight, reduction="sum")


def kl(student, teacher):
    def logits(x):
        return torch.stack([torch.zeros_like(x), x / 1.5], 1).log_softmax(1)

    p = logits(teacher.detach())
    return 1.5**2 * (p.exp() * (p - logits(student))).sum(1).mean()


def normalize(x):
    b = 5 * torch.tanh(x / 5)
    u = b - b.mean()
    v = u.square().mean()
    return u / torch.sqrt(v + 1), (v / (v + 1)).detach()
