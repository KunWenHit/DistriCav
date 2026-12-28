"""Full support graph diffusion and tie-aware neighborhood statistics."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from .features import prepare


def _compute_train_rank_and_roles(graph, train_ids):
    """Fit empirical mid-rank q in [-1, 1]^F and standardized roles strictly on TRAIN."""
    x = graph.x
    n, f = x.shape
    q = np.empty((n, f), dtype=np.float32)
    nt = float(len(train_ids))
    for col in range(f):
        tbl = np.sort(x[train_ids, col])
        t = x[:, col]
        q[:, col] = (
            (tbl.searchsorted(t, "left") + tbl.searchsorted(t, "right")) / nt - 1.0
        ).astype(np.float32)
    roles = np.asarray(graph.roles, dtype=np.float32)
    rm = roles[train_ids].mean(axis=0, keepdims=True)
    rs = roles[train_ids].std(axis=0, keepdims=True)
    rs[rs < 1e-5] = 1.0
    rn = np.clip((roles - rm) / rs, -5.0, 5.0).astype(np.float32)
    return q, rn


def closest_neighbors(n, ptr, sources, targets, distance, degree, k):
    """Retain a total mass of k on long rows, including all boundary ties."""
    keep = np.ones(len(sources), dtype=bool)
    mass = np.ones(len(sources), dtype=np.float32)
    for row in np.flatnonzero(degree > k):
        left, right = ptr[row : row + 2]
        values = distance[left:right]
        cutoff = np.partition(values, k - 1)[k - 1]
        keep[left:right] = values <= cutoff
        tied = values == cutoff
        mass[left:right][tied] = (k - (values < cutoff).sum()) / tied.sum()
    senders, receivers = sources[keep], targets[keep]
    offsets = np.r_[0, np.cumsum(np.bincount(receivers, minlength=n))]
    return offsets, senders, receivers, distance[keep], mass[keep]


def _softmax_kernel_stats(n, indptr_k, u_k, v_k, d_k, d_min, has_r, beta):
    shifted = d_k - d_min[v_k]
    w_raw = np.exp(np.clip(-beta * shifted, -80.0, 0.0)).astype(np.float32)
    z_row = np.bincount(v_k, weights=w_raw, minlength=n).astype(np.float32)
    w_b = (w_raw / np.maximum(z_row[v_k], 1e-12)).astype(np.float32)
    w_sq = np.bincount(v_k, weights=w_b * w_b, minlength=n).astype(np.float32)
    eff_k = np.where(has_r, 1.0 / np.maximum(w_sq, 1e-12), 0.0).astype(np.float32)
    wm = csr_matrix((w_b, u_k, indptr_k), shape=(n, n), dtype=np.float32)
    diag2 = np.asarray(wm.multiply(wm.T).sum(axis=1)).ravel().astype(np.float32)
    return w_b, eff_k, diag2


def relation_kernels(n, u, v, q, rn, topk_sharp=64, beta_soft=4.0, role_w=0.1):
    ones = np.ones(len(u), dtype=np.float32)
    a = csr_matrix((ones, (v, u)), shape=(n, n), dtype=np.float32)
    a.sum_duplicates()
    a.data[:] = 1.0
    a.setdiag(0.0)
    a.eliminate_zeros()
    a.sort_indices()

    indptr = a.indptr.astype(np.int64)
    indices = a.indices.astype(np.int64)
    nnz = len(indices)
    deg = np.diff(indptr).astype(np.float32)
    has_r = deg > 0
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))

    # Full uniform CSR
    inv_deg = np.where(has_r, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    w_unif = inv_deg[rows]
    wu_mat = csr_matrix((w_unif, indices, indptr), shape=(n, n), dtype=np.float32)
    diag2_unif = np.asarray(wu_mat.multiply(wu_mat.T).sum(axis=1)).ravel().astype(np.float32)

    # Exact rank + role L1 distance on every non-self edge in chunks
    dist = np.empty(nnz, dtype=np.float32)
    for st in range(0, nnz, 500000):
        en = min(st + 500000, nnz)
        uu = indices[st:en]
        vv = rows[st:en]
        dist[st:en] = np.abs(q[uu] - q[vv]).mean(axis=1) + role_w * np.abs(rn[uu] - rn[vv]).mean(
            axis=1
        )

    d_min = np.full(n, np.inf, dtype=np.float32)
    np.minimum.at(d_min, rows, dist)
    d_min[~has_r] = 0.0
    d_sum = np.bincount(rows, weights=dist, minlength=n).astype(np.float32)
    d_mean = np.where(has_r, d_sum / np.maximum(deg, 1.0), 0.0).astype(np.float32)

    w_soft, eff_k_soft, diag2_soft = _softmax_kernel_stats(
        n, indptr, indices, rows, dist, d_min, has_r, beta_soft
    )
    k_indptr, k_indices, k_rows, k_dist, mass = closest_neighbors(
        n, indptr, indices, rows, dist, deg, topk_sharp
    )
    w_sharp = (np.exp(np.clip(-20.0 * (k_dist - d_min[k_rows]), -80.0, 0.0)) * mass).astype("f4")
    w_sharp /= np.maximum(
        np.bincount(k_rows, weights=w_sharp, minlength=n).astype("f4")[k_rows], 1e-12
    )
    eff_k_sharp = np.where(
        has_r, 1 / np.maximum(np.bincount(k_rows, weights=w_sharp * w_sharp, minlength=n), 1e-12), 0
    ).astype("f4")
    return dict(
        u_indptr=indptr,
        u_indices=indices,
        w_unif=w_unif,
        diag2_unif=diag2_unif,
        deg=deg,
        w_soft=w_soft,
        eff_k_soft=eff_k_soft,
        diag2_soft=diag2_soft,
        k_indptr=k_indptr,
        k_indices=k_indices,
        w_sharp=w_sharp,
        eff_k_sharp=eff_k_sharp,
        d_min=d_min,
        d_mean=d_mean,
    )


def build_kernels(scope, topk_sharp=64, beta_soft=4.0, role_w=0.1):
    g = scope.graph
    g_prep, _ = prepare(g, scope.train_ids, True)
    q, rn = _compute_train_rank_and_roles(g, scope.train_ids)
    bits = (1, 2, 4) if g.multi else (0,)
    u_all, v_all = g.edges
    rels = []
    for bit in bits:
        if bit:
            mask = (g.types & bit) != 0
            u, v = u_all[mask], v_all[mask]
        else:
            u, v = u_all, v_all
        pack = relation_kernels(
            len(g.x),
            u,
            v,
            q,
            rn,
            topk_sharp=topk_sharp,
            beta_soft=beta_soft,
            role_w=role_w,
        )
        rels.append({k: torch.from_numpy(val) for k, val in pack.items()})
    return dict(
        train_val_sha256=scope.info["train_val_sha256"],
        topk_sharp=topk_sharp,
        beta_soft=beta_soft,
        role_w=role_w,
        n=len(g.x),
        x_scaled=torch.from_numpy(np.array(g_prep.x, copy=True)),
        q_rank=torch.from_numpy(q),
        rels=rels,
    )


class Neighborhoods:
    """One row-normalized transition per relation and scale."""

    def __init__(self, blob, device):
        self.n = blob["n"]
        self.num_rels = len(blob["rels"])
        self.device = torch.device(device)

        self.W_unif, self.W_soft, self.W_sharp = [], [], []
        self.diag2_unif, self.diag2_soft = [], []
        self.deg, self.eff_k_soft, self.eff_k_sharp = [], [], []
        self.d_min, self.d_mean, self.has_r = [], [], []

        for rp in blob["rels"]:
            u_crow = rp["u_indptr"].to(self.device)
            u_col = rp["u_indices"].to(self.device)
            wu_val = rp["w_unif"].to(self.device)
            w_unif = torch.sparse_csr_tensor(
                u_crow, u_col, wu_val, size=(self.n, self.n), device=self.device
            )
            deg_t = rp["deg"].to(self.device)
            d2_u = rp["diag2_unif"].to(self.device)

            self.W_unif.append(w_unif)
            self.diag2_unif.append(d2_u)
            self.deg.append(deg_t)
            self.has_r.append(deg_t > 0)
            self.W_soft.append(
                torch.sparse_csr_tensor(
                    u_crow,
                    u_col,
                    rp["w_soft"].to(self.device),
                    size=(self.n, self.n),
                    device=self.device,
                )
            )
            self.diag2_soft.append(rp["diag2_soft"].to(self.device))
            self.eff_k_soft.append(rp["eff_k_soft"].to(self.device))

            k_crow = rp["k_indptr"].to(self.device)
            k_col = rp["k_indices"].to(self.device)
            self.W_sharp.append(
                torch.sparse_csr_tensor(
                    k_crow,
                    k_col,
                    rp["w_sharp"].to(self.device),
                    size=(self.n, self.n),
                    device=self.device,
                )
            )
            self.eff_k_sharp.append(rp["eff_k_sharp"].to(self.device))
            self.d_min.append(rp["d_min"].to(self.device))
            self.d_mean.append(rp["d_mean"].to(self.device))
        self.has_any = torch.stack(self.has_r, dim=0).any(dim=0)
        self.has_r_mat = torch.stack(self.has_r, dim=1)
        self.log_deg_mat = torch.log1p(torch.stack(self.deg, dim=1))
