from types import SimpleNamespace
import numpy as np


def example(features=5, relations=3):
    """Small deterministic graph with one isolated node and a multi-relation edge."""
    n = 80
    rng = np.random.default_rng(215)
    arcs = {
        (src, dst)
        for src in range(n - 1)
        for dst in [(src + 1) % (n - 1), (src + 2) % (n - 1), 0]
        if src != dst
    }
    arcs |= {(v, u) for u, v in arcs}
    edges = np.array(sorted(arcs, key=lambda a: a[::-1]), dtype="i8").T.copy()
    types = np.zeros(edges.shape[1], dtype="u1")
    if relations == 3:
        types = (1 << ((edges[0] + edges[1]) % 3)).astype("u1")
        types[(edges == 0).any(0)] = 7
    x = rng.normal(size=(n, features)).astype("f4")
    x[3::9] = x[2]
    roles = rng.normal(size=(n, 24)).astype("f4")
    roles[3::9] = roles[2]
    graph = SimpleNamespace(
        x=x, edges=edges, roles=roles, multi=relations == 3, types=types, ds="example"
    )
    return SimpleNamespace(
        graph=graph,
        train_ids=np.arange(12),
        train_y=np.arange(12) % 2,
        val_ids=np.arange(12, 40),
        val_y=np.arange(28) % 2,
        pos_weight=1.0,
        budget="example",
        info={"train_val_sha256": "example"},
    )
