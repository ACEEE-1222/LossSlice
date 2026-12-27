"""Counterbalance and optimizer restoration must preserve matched trajectories."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .inputs import consecutive, train_batches, validation_offset
from .paired import order, recover, stash


class TimingTest(unittest.TestCase):
    def test_eval_matches_last_complete_batches(self):
        with patch("lossslice.ds41.inputs.records", return_value=range(123)):
            self.assertEqual(validation_offset(32768, 4, 4), 26)
            with self.assertRaises(ValueError):
                validation_offset(32768, 4, 31)

    def test_order(self):
        for n in range(2, 7):
            modes = list(range(n))
            for slot in zip(*(order(modes, i) for i in range(n)), strict=True):
                self.assertEqual(sorted(slot), modes)

    def test_update(self):
        torch.manual_seed(9)
        args = SimpleNamespace(lr=1e-5)
        initial = [torch.randn(8, 7), torch.randn(8)]
        p = [torch.nn.Parameter(x.clone()) for x in initial]
        states = dict.fromkeys(("a", "b"))
        for i in range(5):
            for name in order(["a", "b"], i):
                opt = recover(p, args, states[name], initial)
                for t in p:
                    t.grad = torch.full_like(t, (i + 1) * (1 if name == "a" else -1))
                opt.step()
                states[name] = stash(p, opt)
        for name in ("a", "b"):
            opt = recover(p, args, None, initial)
            for i in range(5):
                for t in p:
                    t.grad = torch.full_like(t, (i + 1) * (1 if name == "a" else -1))
                opt.step()
            for a, b in zip(states[name], stash(p, opt), strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_equal_update_uneven_supervision(self):
        counts = [2, 7, 1, 6]

        def load(length, j, group):
            return SimpleNamespace(count=counts[j], i=j)

        with patch("lossslice.ds41.inputs.batch", side_effect=load):
            parts = train_batches(1024, 1, None, 2)
        self.assertEqual([(b.i, b.count) for b in parts], [(2, 7), (3, 7)])
        x = torch.tensor(0.7, requires_grad=True)
        y = torch.arange(7).float()
        for b, block in zip(parts, [y[:1], y[1:]], strict=True):
            ((x - block).square().sum() / b.count).backward()
        expected = torch.autograd.grad((x - y).square().mean(), x)[0]
        torch.testing.assert_close(x.grad, expected)
        a = [k for i in consecutive(3, 2) for k in range(i * 4, i * 4 + 4)]
        self.assertEqual(a, list(range(24, 32)))
        with self.assertRaises(ValueError):
            consecutive(0, 0)
