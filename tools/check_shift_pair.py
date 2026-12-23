"""CPU checks for record 8. Run from the repository root with python -m tools.check_shift_pair."""
import math
import unittest

import torch

from train import (CONFIG, TINY, Model, binned_evidence, group_index, interaction_scores,
                   selected_evidence, thin_queries, to_micro, train_quantiles, triple_evidence)


class BatchChecks(unittest.TestCase):
    def test_micro_batch_size_and_query_cap(self):
        # A change in the prior's row count must not silently split a group.
        for rows in (768, 1024, 4096):
            with self.subTest(rows=rows):
                n = rows // 2
                y = torch.arange(rows).expand(16, -1)
                x = y.float().unsqueeze(-1).expand(-1, -1, 3)
                batch = x, y, torch.full((16,), 3), torch.full((16,), rows), torch.full((16,), n)
                self.assertEqual(len(to_micro(batch, 8)), 2)
                groups = to_micro(batch, 16)
                self.assertEqual(len(groups), 1)
                X, labels, _, _, context = groups[0]
                a, b = thin_queries(X, labels, context, 384, torch.Generator().manual_seed(7))
                self.assertEqual(b.shape, (16, n + 384))
                torch.testing.assert_close(b[:, :n], y[:, :n])
                torch.testing.assert_close(a[..., 0], b.float())
                self.assertTrue((b[:, n:] >= n).all())
                self.assertTrue((b[:, n:].sort().values.diff() > 0).all())


class EvidenceChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(346)

    def test_histograms(self):
        # Compare packed bins, including empty bins, to explicit row exclusion.
        ids = torch.tensor([[[7, 0], [1, 0], [7, 4], [7, 1], [1, 1], [3, 0]]])
        labels = torch.tensor([[2, 1, 0, 0]])
        result = binned_evidence(ids, labels, 4, 8)
        for i, row in enumerate(ids[0]):
            keep = torch.arange(labels.size(1)) != i
            context = labels[0, keep]
            prior = torch.bincount(context, minlength=4) / len(context)
            for j, value in enumerate(row):
                matched = ids[0, :labels.size(1), j][keep] == value
                counts = torch.bincount(context[matched], minlength=4)
                expected = (counts - matched.sum() * prior) / ((matched.sum() + 8) * (prior + 0.01).sqrt())
                torch.testing.assert_close(result[0, i, j], expected)

    def test_half_bin_shift(self):
        # A query on the boundary of the first grid shares its cell with the
        # nearest training point only on the second grid.
        rank = torch.tensor([0.49, 0.1, 0.5]).view(1, 3, 1).expand(-1, -1, 3)
        q = (2 * rank - 1) * math.sqrt(3.)
        y = torch.tensor([[1, 0]])
        values = triple_evidence(q, torch.tensor([[0, 1, 2]]), y, 2)
        self.assertAlmostEqual(values[0, -1, 0, 1].item(), 0.5 * 0.5 / (9 * math.sqrt(0.51)), places=6)

    def test_pair_and_label_exclusion(self):
        n = 1001
        x = torch.randn(1, n + 10, 9)
        y = (x[:, :n, 1] * x[:, :n, 7] < 0).long()
        q = train_quantiles(x, n)
        scores = interaction_scores(q[0, :n], y[0], 8)
        self.assertEqual(scores[1].argmax().item(), 7)
        self.assertEqual(scores[7].argmax().item(), 1)
        idx = group_index(9, 3, (), q.device)
        for feature in (lambda z, t: selected_evidence(z, t, 3),
                        lambda z, t: triple_evidence(z, idx, t, 3)):
            expected = feature(q, y)
            self.assertGreater(expected[:, n:, 1].abs().sum().item(), 0)
            torch.testing.assert_close(feature(q[:, :n + 1], y), expected[:, :n + 1])
            for i in (0, 1, n - 1):
                changed = y.clone()
                changed[:, i] = 2
                torch.testing.assert_close(feature(q, changed)[:, i], expected[:, i])
        self.assertEqual(selected_evidence(q[:, :, :1], y, 3).count_nonzero().item(), 0)

    def test_query_isolation(self):
        config = {**CONFIG, **TINY, "icl_layers": 4, "icl_context_layers": 2}
        model = Model(**config).eval()
        with torch.no_grad():
            # At initialization the residual outputs and evidence projection
            # are zero. Exercise both paths with nonzero weights.
            for p in model.parameters():
                if p.ndim > 1:
                    p.add_(torch.randn_like(p) * 0.01)
            x = torch.randn(2, 80, 7)
            y = torch.randint(0, 4, (2, 64))
            logits = model(x, y)
            single = model(x[:1, :65], y[:1])
            torch.testing.assert_close(single, logits[:1, :1], rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
