"""Uniform and similarity-weighted evidence excluding two-hop self-returns."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .sparse import aggregate


def _safe_logit(p, eps=1e-4):
    pc = p.clamp(eps, 1.0 - eps)
    return torch.log(pc / (1.0 - pc))


class ZeroInitRelPool(nn.Module):
    """Residual relation attention initialized to exact uniform mean across active relations."""

    def __init__(self, dim, num_rels):
        super().__init__()
        self.num_rels = num_rels
        if num_rels > 1:
            self.scorer = nn.Sequential(nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, 1))
            nn.init.zeros_(self.scorer[-1].weight)
            nn.init.zeros_(self.scorer[-1].bias)
        else:
            self.scorer = None

    def forward(self, rel_feats, has_r_mat):
        if self.num_rels == 1:
            return rel_feats[0] * has_r_mat[:, 0:1].to(rel_feats[0].dtype), None
        stacked = torch.stack(rel_feats, dim=1)
        scores = self.scorer(stacked).squeeze(-1).masked_fill(~has_r_mat, -1e9)
        attn = torch.softmax(scores, dim=1) * has_r_mat.to(scores.dtype)
        return (stacked * attn.unsqueeze(-1)).sum(dim=1), attn


def ratio(a, b, pi=0.0):
    return torch.where(b > 1e-5, a / b.clamp_min(1e-5) - pi, torch.zeros_like(a))


def evidence(w, diag, B, pi):
    h = aggregate(w, B)

    def calc(v):
        y, t, n, q = v.T
        return torch.stack([ratio(y, t, pi), ratio(t, n), ratio(q, n, pi)], 1)

    return torch.cat([calc(h), calc(aggregate(w, h) - diag[:, None] * B)], 1)


class UniformBranch(nn.Module):
    """Use identical soft prediction sources with uniform one- and two-hop statistics."""

    def __init__(self, m, seed):
        super().__init__()
        self.node_projection = m.node_projection
        self.head = m.head
        self.pool = m.pool
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 858585)
            self.enc = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(103, 53),
                        nn.LayerNorm(53),
                        nn.GELU(),
                        nn.Dropout(0.3),
                        nn.Linear(53, 64),
                    )
                    for _ in m.base_encs
                ]
            )

    def cache(self, x, kg, pi, B):
        e = self.node_projection(x)
        out = []
        for j, w in enumerate(kg.W_unif):
            dg = kg.diag2_unif[j]
            l = kg.log_deg_mat[:, j] * 0.1
            h = aggregate(w, e)
            h2 = (aggregate(w, h) - dg[:, None] * e) / (1 - dg[:, None]).clamp_min(0.0001)
            a = evidence(w, dg, B, pi)
            c = torch.stack([a[:, 1], a[:, 4], l, dg], 1)
            out.append((torch.cat([h, h2, e - h, l[:, None], a], 1), c))
        return out

    def read(self, cache, kg, i):
        m = kg.has_r_mat[i]
        outs = [
            layer(h[i]) * m[:, j, None] for j, (layer, (h, c)) in enumerate(zip(self.enc, cache))
        ]
        v, w = self.pool(outs, m)
        cues = torch.stack([c[i] for h, c in cache], 1) * m[:, :, None]
        return self.head(v).flatten() * kg.has_any[i], (
            cues[:, 0] if len(cache) == 1 else (cues * w[:, :, None]).sum(1)
        )


class CavityBranch(nn.Module):
    """Combine relation-specific predictions, anchor coverage and prototype contrasts."""

    def __init__(
        self,
        in_dim,
        num_rels,
        d=32,
        drop=0.3,
        prior_mass=4.0,
        lam_bias=-1.0,
    ):
        super().__init__()
        self.num_rels = num_rels
        self.d = d
        self.prior_mass = prior_mass

        self.node_projection = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(64, d),
            nn.LayerNorm(d),
        )
        self.base_encs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(3 * d + 1, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(drop)
                )
                for _ in range(num_rels)
            ]
        )
        self.coh_router = nn.ModuleList(
            [nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1)) for _ in range(num_rels)]
        )
        for net in self.coh_router:
            nn.init.constant_(net[-1].bias, lam_bias)

        # 12 full-support cavity belief features -> zero-init residual
        self.bp_encs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(12, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(drop))
                for _ in range(num_rels)
            ]
        )
        self.bp_projs = nn.ModuleList([nn.Linear(32, 64) for _ in range(num_rels)])
        for p in self.bp_projs:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

        self.diff_w = nn.Parameter(torch.zeros(num_rels, 7))
        with torch.no_grad():
            self.diff_w[:, 3:6].fill_(-0.4)

        self.pool = ZeroInitRelPool(64, num_rels)
        self.head = nn.Sequential(
            nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 1)
        )
        nn.init.normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    def precompute_geometry(self, node_input, kg):
        e = self.node_projection(node_input)
        e_norm = F.normalize(e, p=2, dim=-1, eps=1e-6)
        geo = []
        for r in range(self.num_rels):
            has_r = kg.has_r[r].unsqueeze(1).to(e.dtype)
            ldeg = kg.log_deg_mat[:, r : r + 1] * 0.1
            first_mean = aggregate(kg.W_unif[r], e) * has_r
            second_sum = aggregate(kg.W_unif[r], first_mean)
            dw2_u = kg.diag2_unif[r].unsqueeze(1)
            second_mean = ((second_sum - dw2_u * e) / (1.0 - dw2_u).clamp_min(1e-4)) * has_r
            u_base_r = (
                self.base_encs[r](torch.cat([first_mean, second_mean, e - first_mean, ldeg], dim=1))
                * has_r
            )

            rcues = (
                torch.stack(
                    [
                        kg.d_min[r],
                        kg.d_mean[r] - kg.d_min[r],
                        torch.log1p(kg.eff_k_soft[r]) * 0.1,
                        kg.log_deg_mat[:, r] * 0.1,
                    ],
                    dim=1,
                )
                * has_r
            )
            lam_bp = torch.sigmoid(self.coh_router[r](rcues)) * has_r
            geo.append((u_base_r, lam_bp))
        return e, e_norm, geo

    @torch.no_grad()
    def beliefs(self, embeddings, kg, logits, train_mask):
        """Only detached predictions travel along arcs, including at labeled anchors."""
        q = torch.sigmoid(logits.detach() / 1.5)
        active = torch.ones_like(q)
        # The anchor residual is zero because all nodes send the same kind of soft message.
        messages = torch.stack(
            [
                q,
                logits.detach().clamp(-6, 6),
                active,
                train_mask * q,
                torch.zeros_like(q),
                train_mask,
            ],
            1,
        )
        pos, neg = q * q, (1 - q) * (1 - q)
        prototypes = torch.cat(
            [pos[:, None] * embeddings, neg[:, None] * embeddings, pos[:, None], neg[:, None]], 1
        )
        outputs = []
        for uniform, weighted in zip(kg.W_unif, kg.W_soft):
            first = aggregate(uniform, messages)
            second = aggregate(uniform, first)
            similar = aggregate(weighted, messages)
            similar_second = aggregate(weighted, similar)
            outputs.append(
                (aggregate(weighted, prototypes), similar, similar_second, first, second, messages)
            )
        return outputs

    def read(self, e_norm, geo, rel_blobs, kg, pi0, target_ids, anchor_strength):
        d = self.d
        eps = 1e-6
        logit_pi0 = math.log(max(pi0, 1e-5) / max(1.0 - pi0, 1e-5))
        e_norm_t = e_norm[target_ids]

        anchor_scale = anchor_strength
        rel_outs, direct_terms, gate_cues_list = [], [], []

        for r in range(self.num_rels):
            has_r_vec = kg.has_r[r][target_ids]
            has_r = has_r_vec.unsqueeze(1).to(e_norm.dtype)
            u_base_f, lam_b_f = geo[r]
            u_base_t = u_base_f[target_ids]
            lam_b = lam_b_f[target_ids].squeeze(1)
            dmin_r = kg.d_min[r][target_ids]

            dw2_soft = kg.diag2_soft[r][target_ids]
            dw2_unif = kg.diag2_unif[r][target_ids]
            effk_soft = kg.eff_k_soft[r][target_ids]
            deg_r = kg.deg[r][target_ids]

            proto_base, sf1_all, sf2_all, u1_all, u2_all, base_sc = rel_blobs[r]
            with torch.no_grad():
                agg_proto = proto_base[target_ids]
                agg_sf1 = sf1_all[target_ids, :6]
                agg_sf2 = sf2_all[target_ids, :6]
                agg_u1 = u1_all[target_ids, :6]
                agg_u2 = u2_all[target_ids, :6]
                sc_t = base_sc[target_ids]

                m_pos, m_neg = agg_proto[:, 2 * d].clamp_min(0.0), agg_proto[
                    :, 2 * d + 1
                ].clamp_min(0.0)
                mu_pos_v = (m_pos > 1e-6).unsqueeze(1).to(e_norm.dtype)
                mu_neg_v = (m_neg > 1e-6).unsqueeze(1).to(e_norm.dtype)
                mu_pos_n = (
                    F.normalize(
                        (agg_proto[:, :d] / (m_pos.unsqueeze(1) + eps)) * mu_pos_v,
                        p=2,
                        dim=-1,
                        eps=1e-6,
                    )
                    * mu_pos_v
                )
                mu_neg_n = (
                    F.normalize(
                        (agg_proto[:, d : 2 * d] / (m_neg.unsqueeze(1) + eps)) * mu_neg_v,
                        p=2,
                        dim=-1,
                        eps=1e-6,
                    )
                    * mu_neg_v
                )

                m_tot_sf1 = agg_sf1[:, 2].clamp_min(0.0)
                p_soft = torch.where(
                    m_tot_sf1 > 1e-5,
                    agg_sf1[:, 0].clamp_min(0.0) / (m_tot_sf1 + eps),
                    torch.full_like(m_tot_sf1, pi0),
                ).clamp(0.0, 1.0)
                s_soft = torch.where(
                    m_tot_sf1 > 1e-5, agg_sf1[:, 1] / (m_tot_sf1 + eps), torch.zeros_like(m_tot_sf1)
                ).clamp(-6.0, 6.0)

                m_tot_u = agg_u1[:, 2].clamp_min(0.0)
                p_unif = torch.where(
                    m_tot_u > 1e-5,
                    agg_u1[:, 0].clamp_min(0.0) / (m_tot_u + eps),
                    torch.full_like(m_tot_u, pi0),
                ).clamp(0.0, 1.0)
                s_unif = torch.where(
                    m_tot_u > 1e-5, agg_u1[:, 1] / (m_tot_u + eps), torch.zeros_like(m_tot_u)
                ).clamp(-6.0, 6.0)

                nb_sf2 = agg_sf2 - dw2_soft.unsqueeze(1) * sc_t
                m_tot_sf2 = nb_sf2[:, 2].clamp_min(0.0)
                two_hop_soft_prob = torch.where(
                    m_tot_sf2 > 1e-5,
                    nb_sf2[:, 0].clamp_min(0.0) / (m_tot_sf2 + eps),
                    torch.full_like(m_tot_sf2, pi0),
                ).clamp(0.0, 1.0)
                two_hop_soft_score = torch.where(
                    m_tot_sf2 > 1e-5, nb_sf2[:, 1] / (m_tot_sf2 + eps), torch.zeros_like(m_tot_sf2)
                ).clamp(-6.0, 6.0)

                nb_u2 = agg_u2 - dw2_unif.unsqueeze(1) * sc_t
                m_tot_u2 = nb_u2[:, 2].clamp_min(0.0)
                two_hop_uniform_prob = torch.where(
                    m_tot_u2 > 1e-5,
                    nb_u2[:, 0].clamp_min(0.0) / (m_tot_u2 + eps),
                    torch.full_like(m_tot_u2, pi0),
                ).clamp(0.0, 1.0)
                two_hop_uniform_score = torch.where(
                    m_tot_u2 > 1e-5, nb_u2[:, 1] / (m_tot_u2 + eps), torch.zeros_like(m_tot_u2)
                ).clamp(-6.0, 6.0)

                tau_h = self.prior_mass
                c_pos_u1 = agg_u1[:, 3].clamp_min(0.0) * deg_r
                c_tot_u1 = agg_u1[:, 5].clamp_min(0.0) * deg_r
                dlogit_h1_u = (
                    anchor_scale
                    * (_safe_logit((c_pos_u1 + tau_h * pi0) / (c_tot_u1 + tau_h)) - logit_pi0)
                    * has_r_vec.to(e_norm.dtype)
                )
                conf_h1_u = c_tot_u1 / (c_tot_u1 + tau_h)
                eps_u1 = anchor_scale * (agg_u1[:, 4] * deg_r) / (c_tot_u1 + tau_h)

                c_pos_sf1 = agg_sf1[:, 3].clamp_min(0.0) * effk_soft
                c_tot_sf1 = agg_sf1[:, 5].clamp_min(0.0) * effk_soft
                dlogit_h1_sf = (
                    anchor_scale
                    * (_safe_logit((c_pos_sf1 + tau_h * pi0) / (c_tot_sf1 + tau_h)) - logit_pi0)
                    * has_r_vec.to(e_norm.dtype)
                )
                conf_h1_sf = c_tot_sf1 / (c_tot_sf1 + tau_h)

                c_pos_u2 = nb_u2[:, 3].clamp_min(0.0) * deg_r
                c_tot_u2 = nb_u2[:, 5].clamp_min(0.0) * deg_r
                dlogit_h2_u = (
                    anchor_scale
                    * (_safe_logit((c_pos_u2 + tau_h * pi0) / (c_tot_u2 + tau_h)) - logit_pi0)
                    * has_r_vec.to(e_norm.dtype)
                )

                c_pos_sf2 = nb_sf2[:, 3].clamp_min(0.0) * effk_soft
                c_tot_sf2 = nb_sf2[:, 5].clamp_min(0.0) * effk_soft
                dlogit_h2_sf = (
                    anchor_scale
                    * (_safe_logit((c_pos_sf2 + tau_h * pi0) / (c_tot_sf2 + tau_h)) - logit_pi0)
                    * has_r_vec.to(e_norm.dtype)
                )

            s_cam = lam_b * (s_soft - s_unif)
            two_hop_contrast = lam_b * (two_hop_soft_score - two_hop_uniform_score)
            h1_coh_delta = lam_b * (dlogit_h1_sf - dlogit_h1_u)
            h2_coh_delta = lam_b * (dlogit_h2_sf - dlogit_h2_u)
            p_mix1 = lam_b * p_soft + (1.0 - lam_b) * p_unif
            p_mix2 = lam_b * two_hop_soft_prob + (1.0 - lam_b) * two_hop_uniform_prob
            cos_margin = ((e_norm_t * mu_pos_n).sum(dim=-1) - (e_norm_t * mu_neg_n).sum(dim=-1)) * (
                mu_pos_v.squeeze(1) * mu_neg_v.squeeze(1)
            )

            bp_in = (
                torch.stack(
                    [
                        s_unif * 0.25,
                        two_hop_uniform_score * 0.25,
                        s_cam * 0.25,
                        two_hop_contrast * 0.25,
                        dlogit_h1_u * 0.25,
                        dlogit_h2_u * 0.25,
                        h1_coh_delta * 0.25,
                        h2_coh_delta * 0.25,
                        eps_u1,
                        p_mix1 - pi0,
                        p_mix2 - pi0,
                        cos_margin,
                    ],
                    dim=1,
                )
                * has_r
            )
            delta_bp_r = self.bp_projs[r](self.bp_encs[r](bp_in)) * has_r
            rel_outs.append((u_base_t + delta_bp_r) * has_r)

            dw = self.diff_w[r]
            dw_h1 = F.softplus(10.0 * dw[3]) * 0.1
            dw_h2 = F.softplus(10.0 * dw[4]) * 0.1
            dw_ep = F.softplus(10.0 * dw[5]) * 0.1

            d_term = (
                dw[0] * s_unif
                + dw[1] * two_hop_uniform_score
                + dw[2] * s_cam
                + dw_h1 * dlogit_h1_u
                + dw_h2 * dlogit_h2_u
                + dw_ep * eps_u1
                + dw[6] * cos_margin
            ) * has_r_vec.to(e_norm.dtype)
            direct_terms.append(d_term)
            gate_cues_list.append(
                torch.stack([conf_h1_sf, conf_h1_u, dmin_r, lam_b], dim=1) * has_r
            )

        u, attn = self.pool(rel_outs, kg.has_r_mat[target_ids])
        r_mlp = self.head(u).flatten()
        if self.num_rels == 1:
            r_tot = r_mlp + direct_terms[0]
        else:
            r_tot = r_mlp + (torch.stack(direct_terms, dim=1) * attn).sum(dim=1)
        gate_cues = (
            gate_cues_list[0]
            if self.num_rels == 1
            else (torch.stack(gate_cues_list, dim=1) * attn.unsqueeze(-1)).sum(dim=1)
        )
        r_out = torch.where(kg.has_any[target_ids], r_tot, torch.zeros_like(r_tot))

        return r_out, gate_cues
