import random
import unittest

import torch

from tidylang.data import RandomSegmentCollate


class TestRandomSegmentCollate(unittest.TestCase):
    def _fake_batch(self, lengths):
        return [
            (torch.randn(n), f"utt_{i}.wav", torch.tensor(i % 3, dtype=torch.long))
            for i, n in enumerate(lengths)
        ]

    def test_stacks_variable_length_inputs_to_a_fixed_length(self):
        # Regression test: items of different raw lengths must still collate
        # into one tensor -- this used to crash because segment cropping was
        # done per-item inside the Dataset instead of once per batch.
        batch = self._fake_batch([8000, 24000, 16000, 100])
        collate = RandomSegmentCollate(sample_rate=16000, segment_seconds=1.0, train=False)
        waveforms, paths, labels = collate(batch)
        self.assertEqual(waveforms.shape, (4, 16000))
        self.assertEqual(len(paths), 4)
        self.assertEqual(labels.shape, (4,))

    def test_variable_segment_range_is_consistent_within_one_batch(self):
        batch = self._fake_batch([32000, 32000, 32000])
        collate = RandomSegmentCollate(sample_rate=16000, segment_seconds=(0.5, 2.0), train=True)
        waveforms, _, _ = collate(batch)
        # whatever length got sampled for this batch, every item must share it
        self.assertEqual(len(set(waveforms.shape[1:2])), 1)
        self.assertTrue(8000 <= waveforms.shape[1] <= 32000)

    def test_successive_batches_can_sample_different_lengths(self):
        collate = RandomSegmentCollate(sample_rate=16000, segment_seconds=(0.5, 5.0), train=True)
        random.seed(0)
        lengths = set()
        for _ in range(20):
            batch = self._fake_batch([80000, 80000])
            waveforms, _, _ = collate(batch)
            lengths.add(waveforms.shape[1])
        self.assertGreater(len(lengths), 1, "expected different segment lengths across batches")


if __name__ == "__main__":
    unittest.main()
