import unittest
from districav.predict import predict
from districav.score import evaluate
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from districav.model import DistriCav, METHODS
from districav.inputs import build_inputs
from districav.kernels import closest_neighbors
from districav.metrics import eval_prob_metrics
from districav.train import configure, fit, objective, probability, reseed
from .fixture import example


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def test_boundary_mass(self):
        distance = np.array([0, 1, 1, 1], dtype="f4")
        _, _, _, _, weights = closest_neighbors(
            1, np.array([0, 4]), np.arange(4), np.zeros(4, dtype=int), distance, np.array([4]), 2
        )
        np.testing.assert_allclose(weights, [1, 1 / 3, 1 / 3, 1 / 3])

    def test_methods(self):
        for count in (1, 3):
            scope = example(relations=count)
            x = build_inputs(scope, "cpu")
            for method in METHODS:
                with self.subTest(relations=count, method=method):
                    reseed(123)
                    model = DistriCav(5, count, 123, method)
                    loss = objective(model, x, torch.tensor(scope.train_y), torch.ones(2), 123, 40)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in model.parameters()
                            if p.grad is not None
                        )
                    )
                    model.eval()
                    with torch.no_grad():
                        score = model(x, torch.arange(len(x.x)))
                        direct = model.encode(x)[0]
                    self.assertTrue(torch.isfinite(score).all())
                    self.assertEqual(score[-1], direct[-1])

    def test_replay(self):
        scope = example()
        x = build_inputs(scope, "cpu")
        with TemporaryDirectory() as temp:
            out = Path(temp) / "example"
            config = fit(scope, x, "districav", 123, 12, out)
            cp = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
            model = DistriCav(5, 3, 123)
            model.load_state_dict(cp["state"])
            with torch.no_grad():
                p = probability(model.eval()(x, torch.tensor(scope.val_ids))).numpy()
            for key, value in eval_prob_metrics(p, scope.val_y).items():
                self.assertEqual(value, config["selection"][key])

            predicted = predict(scope, x, cp)
            ids = np.arange(40, 80)
            np.testing.assert_array_equal(predicted["ids"], ids)
            result = evaluate(ids, predicted["probabilities"], predicted["threshold"], ids, ids % 2)
            self.assertTrue(0 <= result["AUROC"] <= 1)
