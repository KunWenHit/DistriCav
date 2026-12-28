"""Verify the published summaries without labels or individual predictions."""

import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
import statistics as stats
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


class ResultTests(unittest.TestCase):
    def test_summary(self):
        from districav.model import METHODS
        from districav.data import SEEDS, SPEC

        data = defaultdict(dict)
        records = read("per_seed.csv")
        self.assertEqual(len(records), 144)
        for row in records:
            key = (row["dataset"], row["training_percent"], row["method"])
            seed = int(row["seed"])
            self.assertNotIn(seed, data[key])
            data[key][seed] = row
            t, n, u, v = [int(row[k]) for k in ("tp", "tn", "fp", "fn")]
            self.assertAlmostEqual(
                float(row["Macro_F1"]), t / (2 * t + u + v) + n / (2 * n + u + v), places=9
            )
        self.assertEqual(set(data), set(product(SPEC, ["1", "40"], METHODS)))
        self.assertEqual(len(read("ablation.csv")), 48)
        self.assertEqual(
            read("main.csv"), [r for r in read("ablation.csv") if r["method"] == "districav"]
        )
        for r in read("ablation.csv"):
            values = data[r["dataset"], r["training_percent"], r["method"]]
            self.assertEqual(set(values), set(SEEDS))
            for metric in ("AUROC", "Macro_F1"):
                x = [100 * float(z[metric]) for z in values.values()]
                self.assertAlmostEqual(stats.mean(x), float(r[metric + "_mean_pct"]), places=7)
                self.assertAlmostEqual(stats.stdev(x), float(r[metric + "_sd_pp"]), places=7)
        pairs = read("paired_differences.csv")
        self.assertEqual(len(pairs), 96)
        for row in pairs:
            key = (row["dataset"], row["training_percent"])
            method = row["comparison"]
            effects = []
            for seed in SEEDS:

                def value(m):
                    return 100 * float(data[(*key, m)][seed][row["metric"]])

                if method == "guidance_interaction":
                    effect = (value("districav") - value("without_graph_guidance")) - (
                        value("uniform_propagation") - value("uniform_without_graph_guidance")
                    )
                else:
                    effect = value("districav") - value(method)
                effects.append(effect)
            self.assertAlmostEqual(stats.mean(effects), float(row["mean_pp"]), places=7)
            self.assertAlmostEqual(stats.stdev(effects), float(row["sd_pp"]), places=7)
            self.assertEqual(int(row["positive"]), sum(e > 1e-10 for e in effects))
            self.assertEqual(int(row["negative"]), sum(e < -1e-10 for e in effects))
