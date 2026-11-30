import os
import tempfile
import unittest

import numpy as np

from tidylang.backends.balr import BALRBackend
from tidylang.backends.cosine import CosineBackend
from tidylang.backends.plda import PLDABackend
from tidylang.bae import BinaryAutoEncoder


def _unit_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class TestCosineBackend(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        en_dir = np.zeros(16, dtype=np.float32)
        en_dir[0] = 10.0
        fr_dir = np.zeros(16, dtype=np.float32)
        fr_dir[1] = 10.0
        self.groups = {
            "en": _unit_normalize(rng.randn(10, 16).astype(np.float32) * 0.1 + en_dir),
            "fr": _unit_normalize(rng.randn(10, 16).astype(np.float32) * 0.1 + fr_dir),
        }

    def test_identification_sanity(self):
        backend = CosineBackend().fit(self.groups)
        scores = backend.log_likelihoods(self.groups["en"][0])
        self.assertGreater(scores["en"], scores["fr"])

    def test_score_matrix_matches_log_likelihoods(self):
        backend = CosineBackend().fit(self.groups)
        test = np.stack([self.groups["en"][0], self.groups["fr"][0]])
        matrix = backend.score_matrix(test)
        for i, row in enumerate(matrix):
            expected = backend.log_likelihoods(test[i])
            for j, key in enumerate(backend.keys):
                self.assertAlmostEqual(row[j], expected[key], places=5)

    def test_enroll_does_not_wipe_existing_classes(self):
        backend = CosineBackend().fit({"en": self.groups["en"]})
        backend.enroll({"fr": self.groups["fr"]})
        self.assertEqual(set(backend.keys), {"en", "fr"})

    def test_save_load_roundtrip(self):
        backend = CosineBackend().fit(self.groups)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "backend.pkl")
            backend.save(path)
            reloaded = CosineBackend.load(path)
        self.assertEqual(reloaded.keys, backend.keys)
        np.testing.assert_allclose(reloaded.centroids["en"], backend.centroids["en"])


class TestPLDABackend(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.rng = rng
        self.dim = 32
        self.num_classes = 20
        self.class_means = rng.randn(self.num_classes, self.dim) * 3.0
        self.groups = {}
        for i in range(self.num_classes):
            pts = self.class_means[i] + rng.randn(15, self.dim) * 0.5
            self.groups[f"class_{i}"] = _unit_normalize(pts).astype(np.float32)

    def test_fit_produces_nonnegative_psi(self):
        backend = PLDABackend(pca_dim=16).fit(self.groups)
        self.assertTrue(np.all(backend.psi >= 0))

    def test_identification_sanity(self):
        backend = PLDABackend(pca_dim=16).fit(self.groups)
        test_pt = _unit_normalize(self.class_means[0] + self.rng.randn(self.dim) * 0.5).astype(np.float32)
        scores = backend.log_likelihoods(test_pt)
        self.assertEqual(max(scores, key=scores.get), "class_0")

    def test_score_matrix_matches_log_likelihoods(self):
        backend = PLDABackend(pca_dim=16).fit(self.groups)
        test = _unit_normalize(self.rng.randn(3, self.dim)).astype(np.float32)
        matrix = backend.score_matrix(test)
        for i in range(len(test)):
            expected = backend.log_likelihoods(test[i])
            for j, key in enumerate(backend.keys):
                self.assertAlmostEqual(matrix[i, j], expected[key], places=5)

    def test_few_shot_enrollment_and_verification(self):
        backend = PLDABackend(pca_dim=16).fit(self.groups)
        target_mean = self.rng.randn(self.dim) * 3.0
        enroll_pts = _unit_normalize(target_mean + self.rng.randn(3, self.dim) * 0.5).astype(np.float32)
        backend.enroll({"unseen": enroll_pts})
        self.assertIn("unseen", backend.keys)

        target_test = _unit_normalize(target_mean + self.rng.randn(self.dim) * 0.5).astype(np.float32)
        nontarget_test = _unit_normalize(self.class_means[10] + self.rng.randn(self.dim) * 0.5).astype(np.float32)
        target_score = backend.verification_score(target_test)["unseen"]
        nontarget_score = backend.verification_score(nontarget_test)["unseen"]
        self.assertGreater(target_score, nontarget_score)

    def test_background_loglik_equals_zero_enrollment_class(self):
        backend = PLDABackend(pca_dim=16).fit(self.groups)
        test_pt = _unit_normalize(self.rng.randn(self.dim)).astype(np.float32)
        background = backend.background_loglik(test_pt)
        zeros = np.zeros_like(backend.psi)
        test_latent = backend._to_latent(test_pt[None, :].astype(np.float64))[0]
        direct = backend._class_loglik(0, zeros, zeros, test_latent)
        self.assertAlmostEqual(background, direct, places=6)


class TestBALRBackend(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(7)
        self.rng = rng
        self.dim = 24
        self.bae = BinaryAutoEncoder(input_dim=self.dim, hidden_dim=32, code_dim=16)
        self.class_means = rng.randn(10, self.dim) * 3.0
        self.groups = {
            f"class_{i}": _unit_normalize(self.class_means[i] + rng.randn(12, self.dim) * 0.5).astype(np.float32)
            for i in range(10)
        }

    def test_fit_produces_positive_beta_params(self):
        backend = BALRBackend(self.bae).fit(self.groups)
        self.assertTrue(np.all(backend.alpha > 0))
        self.assertTrue(np.all(backend.beta > 0))

    def test_score_matrix_matches_log_likelihoods(self):
        backend = BALRBackend(self.bae).fit(self.groups)
        test = _unit_normalize(self.rng.randn(3, self.dim)).astype(np.float32)
        matrix = backend.score_matrix(test)
        for i in range(len(test)):
            expected = backend.log_likelihoods(test[i])
            for j, key in enumerate(backend.keys):
                self.assertAlmostEqual(matrix[i, j], expected[key], places=3)

    def test_save_load_roundtrip(self):
        backend = BALRBackend(self.bae).fit(self.groups)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "balr.pkl")
            backend.save(path)
            reloaded = BALRBackend.load(path)
        np.testing.assert_allclose(reloaded.alpha, backend.alpha)
        np.testing.assert_allclose(reloaded.beta, backend.beta)
        self.assertEqual(reloaded.keys, backend.keys)


if __name__ == "__main__":
    unittest.main()
