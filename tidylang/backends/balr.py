"""BA-LR (Binary Attribute Likelihood Ratio) backend (Section III-C-3 /
III-D-2, Eq. 5 and 8).

Each utterance embedding is first binarized by a pretrained
:class:`tidylang.bae.BinaryAutoEncoder` into a D-dimensional "attribute
activation vector". Each attribute is modeled independently with a
Beta-Bernoulli model: a language-independent Beta(alpha_d, beta_d) prior
over the activation probability of attribute d, estimated by the
Minka (2000) fixed-point algorithm for Dirichlet/Dirichlet-multinomial MLE
(here with 2 "categories" -- active/inactive -- i.e. the Beta special case).

Scoring uses ``lgamma``-based Beta-function ratios throughout for numerical
stability (never evaluates the raw Beta function).
"""
from __future__ import annotations

import pickle

import numpy as np
import torch
from scipy.special import digamma, gammaln

from ..bae import BinaryAutoEncoder


def _fit_beta_bernoulli_prior(activations: np.ndarray, non_activations: np.ndarray,
                               num_iters: int = 1000, eps: float = 1e-6):
    """Minka fixed-point MLE of a Beta prior shared across classes, given
    per-class, per-attribute activation/non-activation counts.

    Args:
        activations, non_activations: ``(num_classes, D)`` counts; for every
            class and attribute, ``activations + non_activations`` equals
            that class's number of enrollment utterances.

    Returns:
        ``alpha, beta``: ``(D,)`` Beta prior parameters.
    """
    counts_per_class = activations + non_activations  # (num_classes, D), identical across d in practice

    p = activations / np.clip(counts_per_class, eps, None)
    mean_p = p.mean(axis=0)
    var_p = p.var(axis=0)
    concentration = np.clip(mean_p * (1 - mean_p) / np.clip(var_p, eps, None) - 1.0, eps, None)
    alpha = np.clip(concentration * mean_p, eps, None)
    beta = np.clip(concentration * (1 - mean_p), eps, None)

    for _ in range(num_iters):
        alpha_sum = alpha + beta
        denom = np.sum(digamma(counts_per_class + alpha_sum) - digamma(alpha_sum), axis=0)
        denom = np.clip(denom, eps, None)

        num_alpha = np.sum(digamma(activations + alpha) - digamma(alpha), axis=0)
        num_beta = np.sum(digamma(non_activations + beta) - digamma(beta), axis=0)

        alpha = np.clip(alpha * num_alpha / denom, eps, None)
        beta = np.clip(beta * num_beta / denom, eps, None)

    return alpha, beta


class BALRBackend:
    def __init__(self, bae: BinaryAutoEncoder, device: str = "cpu"):
        self.bae = bae.to(device).eval()
        self.device = device

        self.keys: list[str] = []
        self.counts: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}  # key -> (active, inactive, K)
        self.alpha: np.ndarray | None = None
        self.beta: np.ndarray | None = None

    @classmethod
    def from_pretrained_bae(cls, bae_checkpoint: str, device: str = "cpu") -> "BALRBackend":
        state = torch.load(bae_checkpoint, map_location=device, weights_only=False)
        bae = BinaryAutoEncoder(
            input_dim=state["input_dim"], hidden_dim=state["hidden_dim"], code_dim=state["code_dim"],
        )
        bae.load_state_dict(state["model_state_dict"])
        return cls(bae, device=device)

    @torch.no_grad()
    def _binarize(self, embeddings: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(embeddings).float().to(self.device)
        z = self.bae.encode(x, hard=True)
        return z.cpu().numpy()

    def fit(self, group_embeddings: dict[str, np.ndarray]):
        keys = list(group_embeddings.keys())
        binary = {k: self._binarize(v) for k, v in group_embeddings.items()}
        activations = np.stack([binary[k].sum(axis=0) for k in keys])
        counts = np.array([binary[k].shape[0] for k in keys])[:, None]
        non_activations = counts - activations

        self.alpha, self.beta = _fit_beta_bernoulli_prior(activations, non_activations)

        self.keys = []
        self.counts = {}
        return self._enroll_binary(dict(zip(keys, binary.values())))

    def enroll(self, group_embeddings: dict[str, np.ndarray]):
        if self.alpha is None:
            raise RuntimeError("BALRBackend.enroll() called before fit() -- no Beta prior yet.")
        binary = {k: self._binarize(v) for k, v in group_embeddings.items()}
        return self._enroll_binary(binary)

    def _enroll_binary(self, binary_group_codes: dict[str, np.ndarray]):
        for key, z in binary_group_codes.items():
            self.counts[key] = (z.sum(axis=0), z.shape[0] - z.sum(axis=0), z.shape[0])
        self.keys = sorted(self.counts.keys())
        return self

    # -- scoring (Eq. 5 for a class, Eq. 8 for the "any other language" background) --

    def _class_loglik(self, active: np.ndarray, inactive: np.ndarray, test_binary: np.ndarray) -> float:
        post_alpha = self.alpha + active + test_binary
        post_beta = self.beta + inactive + (1 - test_binary)
        prior_alpha = self.alpha + active
        prior_beta = self.beta + inactive

        log_post = gammaln(post_alpha) + gammaln(post_beta) - gammaln(post_alpha + post_beta)
        log_prior = gammaln(prior_alpha) + gammaln(prior_beta) - gammaln(prior_alpha + prior_beta)
        return float(np.sum(log_post - log_prior))

    def background_loglik(self, test_embedding: np.ndarray) -> float:
        """``log p(xt | any other language)``, Eq. 8 -- Eq. 5 with no
        enrollment (active=inactive=0)."""
        z = self._binarize(test_embedding[None, :])[0]
        zeros = np.zeros_like(self.alpha)
        return self._class_loglik(zeros, zeros, z)

    def log_likelihoods(self, test_embedding: np.ndarray) -> dict[str, float]:
        """``log p(xt|Li)`` for every enrolled class (Task 1, Eq. 1/5)."""
        z = self._binarize(test_embedding[None, :])[0]
        return {key: self._class_loglik(active, inactive, z)
                for key, (active, inactive, _) in self.counts.items()}

    def verification_score(self, test_embedding: np.ndarray) -> dict[str, float]:
        """Log-likelihood ratio (Task 2, Eq. 6): ``log p(xt|LT) - log p(xt|L_bar_T)``."""
        z = self._binarize(test_embedding[None, :])[0]
        zeros = np.zeros_like(self.alpha)
        background = self._class_loglik(zeros, zeros, z)
        return {key: self._class_loglik(active, inactive, z) - background
                for key, (active, inactive, _) in self.counts.items()}

    def score_matrix(self, test_embeddings: np.ndarray) -> np.ndarray:
        Z = self._binarize(test_embeddings)  # (N, D)
        scores = np.empty((Z.shape[0], len(self.keys)))
        for j, key in enumerate(self.keys):
            active, inactive, _ = self.counts[key]
            prior_alpha = self.alpha + active
            prior_beta = self.beta + inactive
            log_prior = gammaln(prior_alpha) + gammaln(prior_beta) - gammaln(prior_alpha + prior_beta)

            post_alpha = prior_alpha[None, :] + Z
            post_beta = prior_beta[None, :] + (1 - Z)
            log_post = gammaln(post_alpha) + gammaln(post_beta) - gammaln(post_alpha + post_beta)

            scores[:, j] = np.sum(log_post - log_prior[None, :], axis=1)
        return scores

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "bae_input_dim": self.bae.encoder[0].in_features,
                "bae_hidden_dim": self.bae.encoder[0].out_features,
                "bae_code_dim": self.bae.encoder[2].out_features,
                "bae_state_dict": self.bae.state_dict(),
                "keys": self.keys, "counts": self.counts,
                "alpha": self.alpha, "beta": self.beta,
            }, f)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "BALRBackend":
        with open(path, "rb") as f:
            state = pickle.load(f)
        bae = BinaryAutoEncoder(state["bae_input_dim"], state["bae_hidden_dim"], state["bae_code_dim"])
        bae.load_state_dict(state["bae_state_dict"])
        backend = cls(bae, device=device)
        backend.keys = state["keys"]
        backend.counts = state["counts"]
        backend.alpha = state["alpha"]
        backend.beta = state["beta"]
        return backend
