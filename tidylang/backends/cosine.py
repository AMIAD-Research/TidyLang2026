"""Cosine-similarity backend (Section III-C-1 / III-D-1 of the paper).

Unlike PLDA/BA-LR, cosine has no shared background parameters to estimate,
so ``fit`` and ``enroll`` behave identically here (both simply (re)compute
centroids for the given classes) -- they are both provided for API symmetry
with :class:`tidylang.backends.plda.PLDABackend` and
:class:`tidylang.backends.balr.BALRBackend`.
"""
from __future__ import annotations

import pickle

import numpy as np


class CosineBackend:
    def __init__(self):
        self.keys: list[str] = []
        self.centroids: dict[str, np.ndarray] = {}

    def fit(self, group_embeddings: dict[str, np.ndarray]):
        """``group_embeddings``: ``{language_or_enrollment_id: (K, D) array
        of enrollment embeddings}``, already L2-normalized (see
        :func:`tidylang.embeddings.extract_embeddings`).
        """
        self.keys = []
        self.centroids = {}
        return self.enroll(group_embeddings)

    def enroll(self, group_embeddings: dict[str, np.ndarray]):
        """Adds/overwrites centroids for the given classes without touching
        any already-enrolled ones.
        """
        for key, embs in group_embeddings.items():
            centroid = embs.mean(axis=0)
            self.centroids[key] = centroid / (np.linalg.norm(centroid) + 1e-8)
        self.keys = sorted(self.centroids.keys())
        return self

    def log_likelihoods(self, test_embedding: np.ndarray) -> dict[str, float]:
        """Cosine similarity to every enrolled centroid -- used as
        ``log p(xt|Li)`` up to the Eq. 1 softmax normalization (Task 1).
        """
        return {key: float(np.dot(test_embedding, centroid))
                for key, centroid in self.centroids.items()}

    def verification_score(self, test_embedding: np.ndarray) -> dict[str, float]:
        """Task 2 score: cosine is used directly as a similarity, not as a
        likelihood ratio (Eq. 6 does not apply to this backend).
        """
        return self.log_likelihoods(test_embedding)

    def score_matrix(self, test_embeddings: np.ndarray) -> np.ndarray:
        """``(N, D)`` test embeddings -> ``(N, num_keys)`` scores, columns
        ordered as ``self.keys``.
        """
        centroid_matrix = np.stack([self.centroids[k] for k in self.keys])  # (C, D)
        return test_embeddings @ centroid_matrix.T

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"keys": self.keys, "centroids": self.centroids}, f)

    @classmethod
    def load(cls, path: str) -> "CosineBackend":
        with open(path, "rb") as f:
            state = pickle.load(f)
        backend = cls()
        backend.keys = state["keys"]
        backend.centroids = state["centroids"]
        return backend
