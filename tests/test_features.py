from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import numpy as np
from scipy.io import savemat
from scipy.sparse import csr_matrix
from districav.extract import extract_mat
from districav.prepare import make_groups
from districav.pack import pack


class FeatureTests(unittest.TestCase):
    def test_raw_graph(self):
        attrs = np.array([[1, 2], [1, 3], [4, 5], [2, 1]], dtype=np.float32)
        adj = np.array([[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 1, 0]])
        with TemporaryDirectory() as path:

            def read(labels):
                p = Path(path) / "sample.mat"
                savemat(
                    p, {"features": csr_matrix(attrs), "link": csr_matrix(adj), "label": labels}
                )
                fields = dict(extract_mat(p, ["link"]))
                self.assertEqual(set(fields), {"x", "link"})
                graph = pack(4, [fields["link"]])
                return make_groups(fields["x"], graph["edges"], graph["ptr"], graph["degree"])

            np.testing.assert_array_equal(read([0, 0, 1, 0]), read([1, 0, 0, 0]))
