import unittest
import numpy as np
from districav.pack import pack
from districav.split import stratify
from districav.score import evaluate
from districav.metrics import eval_prob_metrics


class ProtocolTests(unittest.TestCase):
    def test_split(self):
        ids = np.arange(10000)
        labels = (ids % 10 == 0).astype(int)
        for fraction in (0.01, 0.4):
            train, val, holdout = stratify(ids, labels, fraction)
            self.assertEqual(len(train[0]), int(len(ids) * fraction))
            self.assertEqual(len(holdout[0]), int(np.ceil(0.67 * (len(ids) - len(train[0])))))
            np.testing.assert_array_equal(np.sort(np.r_[train[0], val[0], holdout[0]]), ids)
            for i, y in [train, val, holdout]:
                self.assertTrue(np.all(np.diff(i) > 0))
                np.testing.assert_array_equal(y, labels[i])

    def test_edges(self):
        a = np.array([[1, 1, 2, 3], [0, 0, 2, 1]])
        b = np.array([[1, 0], [0, 1]])
        values = pack(4, [a, b])
        np.testing.assert_array_equal(values["edges"], [[1, 0, 3], [0, 1, 1]])
        np.testing.assert_array_equal(values["types"], [3, 2, 1])
        np.testing.assert_array_equal(values["ptr"], [0, 1, 3, 3, 3])

    def test_decision_rule(self):
        i = np.arange(4)
        p = np.array([0.2, 0.4, 0.5, 0.7])
        y = np.array([0, 0, 0, 1])
        self.assertEqual(evaluate(i, p, 0.5, i, y)["Macro-F1"], 1.0)
        with self.assertRaises(ValueError):
            evaluate(i, p, 0.5, i[::-1], y)
        y = np.array([0, 0, 1, 1])
        self.assertEqual(eval_prob_metrics(np.array([0.0, 0.0, 1.0, 1.0]), y)["threshold"], 0.05)
