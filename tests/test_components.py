import unittest

import torch

from tidylang.bae import BinaryAutoEncoder
from tidylang.losses import AAMClassifier
from tidylang.mhfa import MHFA


class TestMHFA(unittest.TestCase):
    def test_forward_shape(self):
        num_layers = 13
        mhfa = MHFA(num_layers=num_layers, input_dim=64, latent_dim=16, output_dim=32, num_heads=4)
        hidden_states = torch.randn(5, 20, 64, num_layers)
        out = mhfa(hidden_states)
        self.assertEqual(out.shape, (5, 32))

    def test_padding_mask_changes_output(self):
        num_layers = 5
        mhfa = MHFA(num_layers=num_layers, input_dim=32, latent_dim=8, output_dim=16, num_heads=2)
        hidden_states = torch.randn(2, 10, 32, num_layers)
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[:, 5:] = False  # second half padded

        out_masked = mhfa(hidden_states, padding_mask=mask)
        out_unmasked = mhfa(hidden_states)
        self.assertFalse(torch.allclose(out_masked, out_unmasked))


class TestAAMClassifier(unittest.TestCase):
    def test_training_forward_backward(self):
        clf = AAMClassifier(embedding_dim=32, num_classes=10, margin=0.3, scale=30.0)
        embeddings = torch.randn(5, 32, requires_grad=True)
        labels = torch.randint(0, 10, (5,))
        loss, logits = clf(embeddings, labels)
        self.assertEqual(logits.shape, (5, 10))
        loss.backward()
        self.assertIsNotNone(embeddings.grad)

    def test_cosine_logits_are_bounded_by_scale(self):
        clf = AAMClassifier(embedding_dim=16, num_classes=4, scale=30.0)
        embeddings = torch.randn(3, 16)
        logits = clf.cosine_logits(embeddings)
        self.assertTrue(torch.all(logits.abs() <= 30.0 + 1e-4))


class TestBinaryAutoEncoder(unittest.TestCase):
    def test_binary_output(self):
        bae = BinaryAutoEncoder(input_dim=20, hidden_dim=16, code_dim=12)
        x = torch.randn(8, 20)
        reconstruction, code = bae(x)
        self.assertEqual(reconstruction.shape, x.shape)
        self.assertEqual(code.shape, (8, 12))
        unique_values = set(code.detach().flatten().tolist())
        self.assertTrue(unique_values.issubset({0.0, 1.0}))

    def test_straight_through_gradient_flows(self):
        bae = BinaryAutoEncoder(input_dim=20, hidden_dim=16, code_dim=12)
        x = torch.randn(8, 20, requires_grad=True)
        loss = bae.reconstruction_loss(x)
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
