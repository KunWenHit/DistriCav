"""DistriCav for semi-supervised node anomaly detection."""

from dataclasses import dataclass
import torch
from torch import nn
from .distribution import DistributionEncoder
from .beliefs import CavityBranch, UniformBranch


@dataclass(frozen=True)
class Method:
    graph: str = "cavity"
    teach_distribution: bool = True
    teach_graph: bool = True
    divergence: str = "alignment"


METHODS = {
    "districav": Method(),
    "distribution_only": Method("none", False, False),
    "joint_prediction": Method(teach_distribution=False, teach_graph=False),
    "without_graph_guidance": Method(teach_distribution=False),
    "without_distribution_guidance": Method(teach_graph=False),
    "uniform_propagation": Method("uniform"),
    "bidirectional_kl": Method(divergence="kl"),
    "uniform_without_graph_guidance": Method("uniform", False),
}


class DistriCav(nn.Module):
    """Cache both views once per step, then read the supervised and sampled nodes separately."""

    def __init__(self, features, num_rels, seed, method="districav"):
        super().__init__()
        self.method = METHODS[method]
        self.num_rels = num_rels
        self.tau_logit = 3.0
        self.g_center = 0.4
        self.g_span = 0.2
        self.rms_momentum = 0.1
        self.register_buffer("rms_s", torch.tensor(3.0))
        self.register_buffer("rms_r", torch.tensor(3.0))
        self.register_buffer("rms_steps", torch.tensor(0, dtype=torch.long))
        self.distribution = DistributionEncoder(features, num_rels, seed)
        self.graph = None
        self.gate_net = None
        if self.method.graph != "none":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 858585)
                self.graph = CavityBranch(3 * features, num_rels)
                self.gate_net = nn.Sequential(
                    nn.Linear(6, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 1, bias=False)
                )
                nn.init.zeros_(self.gate_net[-1].weight)
            if self.method.graph == "uniform":
                self.graph = UniformBranch(self.graph, seed)

    def encode(self, inputs):
        s, _ = self.distribution(
            inputs.x, inputs.moments, (inputs.own, inputs.slots), inputs.contrasts, inputs.kernels
        )
        if self.graph is None:
            return s, None
        k = inputs.kernels
        mask = inputs.train_mask
        prior = inputs.prior
        if self.method.graph == "uniform":
            q = torch.sigmoid(s.detach() / 1.5)
            msg = torch.stack([mask * q, mask, torch.ones_like(mask), q], 1)
            cache = self.graph.cache(inputs.node_input, k, prior, msg)
            return s, lambda ids: self.graph.read(cache, k, ids)
        emb, normalized, geometry = self.graph.precompute_geometry(inputs.node_input, k)
        beliefs = self.graph.beliefs(emb, k, s, mask)
        return s, lambda ids: self.graph.read(
            normalized, geometry, beliefs, k, prior, ids, inputs.anchor_strength
        )

    def forward(self, inputs, ids):
        s, read = self.encode(inputs)
        if read is None:
            return s[ids]
        r, cues = read(ids)
        return self.fuse(s[ids], r, inputs.kernels.has_any[ids], cues)[0]

    @torch.no_grad()
    def update_logit_rms(self, s_unlab, r_unlab):
        """Track detached scales on connected nodes outside the training set."""
        if not self.training or s_unlab is None or r_unlab is None or s_unlab.numel() == 0:
            return
        cur_s = torch.sqrt((s_unlab.detach().float() ** 2).mean()).clamp_min(self.tau_logit)
        cur_r = torch.sqrt((r_unlab.detach().float() ** 2).mean()).clamp_min(self.tau_logit)
        if int(self.rms_steps.item()) == 0:
            self.rms_s.copy_(cur_s)
            self.rms_r.copy_(cur_r)
        else:
            m = self.rms_momentum
            self.rms_s.mul_(1.0 - m).add_(cur_s, alpha=m)
            self.rms_r.mul_(1.0 - m).add_(cur_r, alpha=m)
        self.rms_steps.add_(1)

    def fuse(self, s, r, has_any, gate_cues, return_raw=False):
        if r is None:
            return (s, None, None) if return_raw else (s, None)
        if s is None:
            return (r, None, None) if return_raw else (r, None)
        tau = self.tau_logit
        s_core = tau * torch.tanh(s / tau)
        r_core = tau * torch.tanh(r / tau)
        g_in = torch.cat(
            [
                gate_cues,
                s_core.detach().abs().unsqueeze(1) / tau,
                (r_core.detach() - s_core.detach()).abs().unsqueeze(1) / (2.0 * tau),
            ],
            dim=1,
        )
        u_g = self.gate_net(g_in).flatten()
        g = self.g_center + self.g_span * torch.tanh(u_g)
        if self.training:
            # Bound both branch scores while fitting the gate.
            z = (1.0 - g) * s_core + g * r_core
        else:
            # Restore score tails using the fixed training scales.
            sig_s = self.rms_s.clamp_min(tau)
            sig_r = self.rms_r.clamp_min(tau)
            z = (1.0 - g) * (s_core + s / sig_s) + g * (r_core + r / sig_r)
        z_out = torch.where(has_any, z, s)
        if return_raw:
            return z_out, g, u_g
        return z_out, g
