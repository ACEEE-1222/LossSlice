"""CPU tests for all 20 CP transitions and the physical sliding window."""

import unittest

import numpy as np

from lossslice.planner import reader_plan

from .plan import overlapping_ranges, segments, shard, slots, transition


class LayoutTest(unittest.TestCase):
    def test_plans(self):
        for t in ((0,), (1, 2, 77, 811, 4095), (2014, 2101, 2102, 4090)):
            for name in ("b0", "b1", "b128", "b512", "tight", "exact", "dense"):
                args = dict(mode={"dense": "full", "tight": "tight_span"}.get(name, name))
                if name[0] == "b":
                    args = dict(mode="replay", replay_radius=int(name[1:]))
                expected = reader_plan(t, (0, 4096), (127,) * 20, **args)
                actual = segments(t, 4096, name)
                for x, y in zip(expected.rows, actual, strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_cp(self):
        t = (0, 12, 87, 2014, 2101, 2102, 4090)
        for mode in ("b0", "b128", "tight", "exact"):
            path = segments(t, 4096, mode)
            for src, dst in zip((np.arange(4096),) + path, (*path, np.asarray(t)), strict=True):
                for cp in (1, 2, 8, 16):
                    if np.array_equal(src, dst):
                        self.assertIsNone(transition(src, dst, cp, 0))
                        continue
                    moves = [transition(src, dst, cp, r) for r in range(cp)]
                    sends = []
                    for rank, m in enumerate(moves):
                        part, _ = shard(src, cp, rank)
                        sends.append(np.split(part[m.take], np.cumsum(m.send)[:-1]))
                    for rank, m in enumerate(moves):
                        x = [send[rank] for send in sends]
                        self.assertEqual(m.recv, [len(z) for z in x])
                        np.testing.assert_array_equal(np.concatenate(x), shard(dst, cp, rank)[0])

    def test_overlapping_ranges(self):
        rng = np.random.default_rng(434)
        for cp in (1, 2, 8, 16, 32):
            for n, m in [(1, 1), (5, 2), (21, 7), (241, 17), (400, 121), (971, 805)]:
                src = np.sort(rng.choice(1280, size=n, replace=False))
                dst = np.sort(rng.choice(src, size=m, replace=False))
                moves = [overlapping_ranges(src, dst, cp, j) for j in range(cp)]
                chunks = []
                for j, (_, move) in enumerate(moves):
                    x = shard(src, cp, j)[0]
                    chunks.append(np.split(x[move.take], np.cumsum(move.send)[:-1]))
                visits = np.zeros(1280)
                expected = np.zeros(1280)
                for r, (start, move) in enumerate(moves):
                    take = [v[r] for v in chunks]
                    self.assertEqual(move.recv, [len(p) for p in take])
                    received = np.concatenate(take)
                    np.testing.assert_array_equal(received, src[start : start + len(received)])
                    queries, _ = shard(dst, cp, r)
                    lookup = slots(src, queries, 1280)
                    valid_ids = lookup[lookup >= 0]
                    window = received[valid_ids - start]
                    np.testing.assert_array_equal(window, src[valid_ids])
                    np.add.at(expected, src[valid_ids], r + 1)
                    grad = np.bincount(valid_ids - start, minlength=len(received)) * (r + 1)
                    for v, p in zip(take, np.split(grad, np.cumsum(move.recv)[:-1]), strict=True):
                        np.add.at(visits, v, p)
                np.testing.assert_array_equal(visits, expected)

    def test_gaps(self):
        src = np.array([0, 1, 54, 72, 829, 942, 1204, 1205, 2083, 3012])
        for i, window in zip(src, slots(src, src, 4096), strict=True):
            visible = src[window[window >= 0]]
            np.testing.assert_array_equal(visible, src[(src <= i) & (src > i - 128)])


if __name__ == "__main__":
    unittest.main()
