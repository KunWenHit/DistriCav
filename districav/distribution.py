"""Node attributes, empirical ranks and relation-specific neighborhood deviations."""

import torch
from torch import nn
from .sparse import aggregate


class Compact(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(3 * d + 1, 32), nn.LayerNorm(32), nn.GELU())
        self.fuse = nn.Linear(32, 128, bias=False)

    def forward(self, m):
        active = m[:, :, -1:]
        h = (self.project(m[:, :, :-1]) * active).sum(1) / active.sum(1).clamp_min(1)
        return self.fuse(h)


class AttributeEncoder(nn.Module):
    """Project node and relation statistics before combining views."""

    def __init__(self, features, seed):
        super().__init__()
        f = features
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1251)
            self.peer = nn.Sequential(
                nn.Linear(f, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.peer[-1].weight)
            nn.init.zeros_(self.peer[-1].bias)
            torch.manual_seed(seed + 3107)
            self.context = Compact(f)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 193017)

            def branch(d):
                return nn.Sequential(nn.Linear(d, 32), nn.LayerNorm(32), nn.GELU())

            self.own = branch(4 * f)
            self.relation = branch(5 * f + 72)
            self.projection = nn.Linear(131, 128)
            nn.init.zeros_(self.projection.weight)
            nn.init.zeros_(self.projection.bias)

    def forward(self, x, m, features):
        ctx = self.context(m)
        h = self.peer[1](self.peer[0](x)) + ctx
        own, rel = features
        mask = rel[:, :, -1:]
        slots = torch.cat((self.relation(rel[:, :, :-1]) * mask, mask), 2)
        return h + self.projection(torch.cat((self.own(own), slots.flatten(1)), 1))


class RelationAttentionPool(nn.Module):
    """Node-adaptive attention pooling across active native relations (clean pass-through for R=1)."""

    def __init__(self, dim, num_rels, extra_dim=0):
        super().__init__()
        self.num_rels = num_rels
        if num_rels > 1:
            self.scorer = nn.Sequential(
                nn.Linear(dim + extra_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
        else:
            self.scorer = None

    def forward(self, rel_feats, has_r_mat, extra_list=None):
        # rel_feats: list of R tensors (N, D)
        if self.num_rels == 1:
            return rel_feats[0] * has_r_mat[:, 0:1].to(rel_feats[0].dtype), None
        stacked = torch.stack(rel_feats, dim=1)  # (N, R, D)
        if extra_list is not None:
            ext = torch.stack(extra_list, dim=1)
            inp = torch.cat([stacked, ext], dim=-1)
        else:
            inp = stacked
        scores = self.scorer(inp).squeeze(-1)  # (N, R)
        scores = scores.masked_fill(~has_r_mat, -1e9)
        attn = torch.softmax(scores, dim=1) * has_r_mat.to(scores.dtype)  # (N, R)
        pooled = (stacked * attn.unsqueeze(-1)).sum(dim=1)
        return pooled, attn


def neighborhood_contrasts(q, kg):
    """Contrast the closest neighbors with all neighbors in empirical rank space."""
    coh_feats = []
    with torch.no_grad():
        for r in range(kg.num_rels):
            has_r = kg.has_r[r].unsqueeze(1).to(q.dtype)
            mu_u = aggregate(kg.W_unif[r], q) * has_r
            mu_c = aggregate(kg.W_sharp[r], q) * has_r
            coh_feats.append(
                torch.cat(
                    [
                        mu_c - mu_u,
                        (q - mu_c).abs(),
                        kg.d_min[r].unsqueeze(1),
                        torch.log1p(kg.eff_k_sharp[r]).unsqueeze(1) * 0.1,
                    ],
                    dim=1,
                )
                * has_r
            )
    return coh_feats


class DistributionEncoder(nn.Module):
    """Combine node, distribution and similarity features."""

    def __init__(self, fdim, nrels, seed):
        super().__init__()
        self.nrels = nrels
        self.base = AttributeEncoder(fdim, seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 919191)
            self.coh_enc = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(2 * fdim + 2, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.35)
                    )
                    for _ in range(nrels)
                ]
            )
            self.coh_pool = RelationAttentionPool(32, nrels)
            self.coh_proj = nn.Linear(32, 128)
            nn.init.zeros_(self.coh_proj.weight)
            nn.init.zeros_(self.coh_proj.bias)

    def forward(self, x, m, features, coh_feats, kg):
        h = self.base(x, m, features)
        outs = []
        for r in range(self.nrels):
            has_r = kg.has_r[r].unsqueeze(1).to(x.dtype)
            outs.append(self.coh_enc[r](coh_feats[r]) * has_r)
        uc, _ = self.coh_pool(outs, kg.has_r_mat)
        h = h + self.coh_proj(uc)
        h_act = self.base.peer[2](h)
        s = self.base.peer[4](self.base.peer[3](h_act)).flatten()
        return s, h_act
