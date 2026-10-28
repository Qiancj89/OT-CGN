"""Focused checks for exact distance and paired AUC computations."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import unittest
import numpy as np
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import roc_auc_score
from evaluate_multiseed import auc_batch, seg_metrics


class EvaluationTests(unittest.TestCase):
    def test_hausdorff_matches_legacy(self):
        rng = np.random.default_rng(4)
        for _ in range(10):
            p, g = rng.random((25, 25)) > .6, rng.random((25, 25)) > .7
            a, b = np.argwhere(p), np.argwhere(g)
            expected = max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0])
            self.assertAlmostEqual(seg_metrics(p, g)['HD'], expected)

    def test_empty_legacy_convention(self):
        z = np.zeros((4, 4))
        self.assertEqual(seg_metrics(z, z)['DSC'], 1)
        self.assertEqual(seg_metrics(z, z)['HD'], 362)

    def test_batched_auc_and_ties(self):
        y = np.array([0, 1, 0, 1, 0])
        p = np.array([.1, .3, .3, .9, .8])
        scores = np.tile(p, (3, 9, 1))
        self.assertTrue(np.allclose(auc_batch(y, scores), roc_auc_score(y, p)))
        self.assertTrue(np.allclose(auc_batch(y, scores) - auc_batch(y, scores), 0))


if __name__ == '__main__':
    unittest.main()
