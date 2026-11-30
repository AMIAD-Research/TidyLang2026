"""Two-covariance Gaussian PLDA backend (Section III-C-2 / III-D-2, Eq. 3-4-7).

Generative model (Eq. 3): ``x = m + A*e``, ``e ~ N(v, I)``, ``v ~ N(0, Psi)``,
with ``Psi`` diagonal in the basis that simultaneously diagonalizes the
within- and between-class covariance of the (PCA-reduced, centered,
length-normalized) training embeddings -- the classic "two-covariance" /
simplified PLDA of Ioffe (2006).

Usage mirrors the paper's two-step protocol (Fig. 2):

1. :meth:`fit` on the training manifest (e.g. the 35 or 130 languages):
   estimates the shared background parameters ``(m, V, Psi)`` by a
   generalized eigendecomposition of the between/within class scatter, and
   immediately enrolls the given classes (ready for Task 1 scoring).
2. :meth:`enroll` on a handful of utterances per *new* target language
   (Task 2, few-shot): projects them through the *frozen* background model
   and only accumulates their sufficient statistics -- the background model
   itself is never re-estimated from few-shot data.
"""
from __future__ import annotations

import pickle

import numpy as np
from scipy.linalg import eigh


class PLDABackend:
    def __init__(self, pca_dim: int = 128, eps: float = 1e-6):
        self.pca_dim = pca_dim
        self.eps = eps

        self.keys: list[str] = []
        self.stats: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}  # key -> (K, s, q) in latent space

        self.pca_mean: np.ndarray | None = None
        self.pca_components: np.ndarray | None = None  # (pca_dim, D)
        self.proj_mean: np.ndarray | None = None
        self.V: np.ndarray | None = None  # (pca_dim, pca_dim) simultaneous diagonalizer
        self.psi: np.ndarray | None = None  # (pca_dim,) across-class latent variance

    # -- preprocessing: PCA -> center -> length-norm -> project to the PLDA latent space --

    def _pca_project(self, X: np.ndarray) -> np.ndarray:
        return (X - self.pca_mean) @ self.pca_components.T

    def _to_latent(self, X: np.ndarray) -> np.ndarray:
        Xp = self._pca_project(X) - self.proj_mean
        norm = np.linalg.norm(Xp, axis=1, keepdims=True)
        Xp = Xp / np.clip(norm, self.eps, None)
        return Xp @ self.V

    # -- background model estimation --

    def fit(self, group_embeddings: dict[str, np.ndarray]):
        """Estimates ``(m, V, Psi)`` from ``group_embeddings`` (one group per
        class, e.g. training language) and enrolls those same groups.
        """
        keys = list(group_embeddings.keys())
        sizes = [len(group_embeddings[k]) for k in keys]
        X = np.concatenate([group_embeddings[k] for k in keys], axis=0).astype(np.float64)
        n_total, in_dim = X.shape
        pca_dim = min(self.pca_dim, in_dim, n_total - 1)

        self.pca_mean = X.mean(axis=0)
        Xc = X - self.pca_mean
        # Thin SVD instead of an explicit covariance eigendecomposition: cheaper
        # and numerically better-conditioned for tall, skinny embedding matrices.
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.pca_components = Vt[:pca_dim]

        Xp = self._pca_project(X)
        self.proj_mean = Xp.mean(axis=0)
        Xp = Xp - self.proj_mean
        norm = np.linalg.norm(Xp, axis=1, keepdims=True)
        Xp = Xp / np.clip(norm, self.eps, None)

        global_mean = Xp.mean(axis=0)
        within = np.zeros((pca_dim, pca_dim))
        between = np.zeros((pca_dim, pca_dim))
        start = 0
        for size in sizes:
            Xg = Xp[start:start + size]
            start += size
            class_mean = Xg.mean(axis=0)
            centered = Xg - class_mean
            within += centered.T @ centered
            between += size * np.outer(class_mean - global_mean, class_mean - global_mean)
        within /= n_total
        between /= n_total

        # Generalized eigenproblem between*w = lambda*within*w: W simultaneously
        # diagonalizes both scatter matrices (Ioffe 2006 "two-covariance" shortcut).
        within_reg = within + self.eps * np.eye(pca_dim)
        _, W = eigh(between, within_reg)

        within_diag = np.clip(np.diag(W.T @ within_reg @ W), self.eps, None)
        between_diag = np.clip(np.diag(W.T @ between @ W), 0.0, None)
        eigen_ratio = between_diag / within_diag

        num_classes = len(keys)
        n_avg = n_total / num_classes
        if n_avg > 1 + 1e-6:
            # Bias correction for the fact that each class mean is itself a
            # noisy estimate from ~n_avg samples: Var(class mean) = Psi + 1/n_avg.
            psi = n_avg / (n_avg - 1) * eigen_ratio - 1.0 / (n_avg - 1)
        else:
            psi = eigen_ratio
        self.psi = np.clip(psi, 0.0, None)
        self.V = W

        self.keys = []
        self.stats = {}
        return self.enroll(group_embeddings)

    # -- per-class enrollment statistics --

    def enroll(self, group_embeddings: dict[str, np.ndarray]):
        if self.V is None:
            raise RuntimeError("PLDABackend.enroll() called before fit() -- no background model yet.")
        for key, embs in group_embeddings.items():
            u = self._to_latent(embs.astype(np.float64))
            self.stats[key] = (u.shape[0], u.sum(axis=0), (u ** 2).sum(axis=0))
        self.keys = sorted(self.stats.keys())
        return self

    # -- scoring (Eq. 4 for a class, Eq. 7 for the "any other language" background) --

    def _class_loglik(self, count: int, first_moment: np.ndarray, second_moment: np.ndarray,
                       test_latent: np.ndarray) -> float:
        denom = 1.0 + (1 + count) * self.psi
        term = ((1 + count) * np.log(2 * np.pi) + np.log(denom) + second_moment + test_latent ** 2
                - (first_moment + test_latent) ** 2 * self.psi / denom)
        return float(-0.5 * np.sum(term))

    def background_loglik(self, test_embedding: np.ndarray) -> float:
        """``log p(xt | any other language)``, Eq. 7 -- equal to Eq. 4 with
        zero enrollment (count=0), independent of the candidate class.
        """
        test_latent = self._to_latent(test_embedding[None, :].astype(np.float64))[0]
        zeros = np.zeros_like(self.psi)
        return self._class_loglik(0, zeros, zeros, test_latent)

    def log_likelihoods(self, test_embedding: np.ndarray) -> dict[str, float]:
        """``log p(xt|Li)`` for every enrolled class (Task 1, Eq. 1/4)."""
        test_latent = self._to_latent(test_embedding[None, :].astype(np.float64))[0]
        return {key: self._class_loglik(k, s, q, test_latent) for key, (k, s, q) in self.stats.items()}

    def verification_score(self, test_embedding: np.ndarray) -> dict[str, float]:
        """Log-likelihood ratio (Task 2, Eq. 6): ``log p(xt|LT) - log p(xt|L_bar_T)``."""
        background = self.background_loglik(test_embedding)
        return {key: ll - background for key, ll in self.log_likelihoods(test_embedding).items()}

    def score_matrix(self, test_embeddings: np.ndarray) -> np.ndarray:
        """Vectorized ``log_likelihoods`` over ``(N, D)`` test embeddings ->
        ``(N, num_keys)``, columns ordered as ``self.keys``.
        """
        U = self._to_latent(test_embeddings.astype(np.float64))  # (N, pca_dim)
        scores = np.empty((U.shape[0], len(self.keys)))
        for j, key in enumerate(self.keys):
            count, first_moment, second_moment = self.stats[key]
            denom = 1.0 + (1 + count) * self.psi
            const = (1 + count) * np.log(2 * np.pi) + np.log(denom) + second_moment
            cross = (first_moment[None, :] + U) ** 2 * (self.psi / denom)[None, :]
            scores[:, j] = -0.5 * np.sum(const[None, :] + U ** 2 - cross, axis=1)
        return scores

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: str) -> "PLDABackend":
        backend = cls()
        with open(path, "rb") as f:
            backend.__dict__.update(pickle.load(f))
        return backend
