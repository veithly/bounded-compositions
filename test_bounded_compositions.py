import unittest
from itertools import product
from math import comb

from bounded_compositions import BoundedCompositions as Index


class Tests(unittest.TestCase):
    def check_all(self, caps):
        by_sum = {}
        for row in product(*(range(c + 1) for c in caps)):
            by_sum.setdefault(sum(row), []).append(row)
        for total in range(-1, sum(caps) + 2):
            expected = by_sum.get(total, [])
            idx = Index(iter(caps), total)
            self.assertEqual(idx.count, len(expected))
            for i, row in enumerate(expected):
                self.assertEqual(idx.rank(iter(row)), i)
                self.assertEqual(idx.unrank(i), row)
            for bad in (-1, len(expected)):
                with self.assertRaises(IndexError):
                    idx.unrank(bad)

    def test_exhaustive(self):
        for n in range(6):
            for caps in product(range(4), repeat=n):
                self.check_all(caps)

    def test_sparse_branch_exhaustive(self):
        # Force the same decision via the public API, without inspecting the tables.
        # A trailing huge coordinate and matching offset make the total large.
        large = 10**24
        for n in range(5):
            for caps in product(range(3), repeat=n):
                small = list(product(*(range(x + 1) for x in caps)))
                for t in (large, large + 1):
                    idx = Index(caps + (2 * large,), t)
                    self.assertEqual(idx.count, len(small))
                    for i, row in enumerate(small):
                        full = row + (t - sum(row),)
                        self.assertEqual(idx.unrank(i), full)
                        self.assertEqual(idx.rank(full), i)

    def test_binomial(self):
        idx = Index([1] * 200, 100)
        self.assertEqual(idx.count, comb(200, 100))
        for i in (0, 10**40, idx.count // 2, idx.count - 1):
            self.assertEqual(idx.rank(idx.unrank(i)), i)

    def test_huge_target(self):
        m = 10**80
        for total in (m, 3 * m):
            idx = Index([m] * 4, total)
            self.assertEqual(idx.count, comb(m + 3, 3))
            for i in (0, 1, 2**300, idx.count // 2, idx.count - 1):
                self.assertEqual(idx.rank(idx.unrank(i)), i)
        idx = Index([m, m, m, m], 2 * m)
        self.assertEqual(idx.count, comb(2 * m + 3, 3) - 4 * comb(m + 2, 3))

    def test_empty_and_zero(self):
        for caps in ([], [0], [0, 0, 0]):
            idx = Index(caps, 0)
            self.assertEqual(idx.count, 1)
            self.assertEqual(idx.unrank(0), tuple(caps))
            self.assertEqual(idx.rank(caps), 0)
            self.assertEqual(Index(caps, 1).count, 0)

    def test_bad_inputs(self):
        for x in (True, False, 1.0, None, "1", []):
            with self.assertRaises(TypeError):
                Index([x], 1)
            with self.assertRaises(TypeError):
                Index([1], x)
            with self.assertRaises(TypeError):
                Index([1], 1).rank([x])
            with self.assertRaises(TypeError):
                Index([1], 1).unrank(x)
        for xs in (None, 1, "", b"", bytearray()):
            with self.assertRaises(TypeError):
                Index(xs, 0)
        with self.assertRaises(ValueError):
            Index([0, -1], 0)
        idx = Index([2, 2], 2)
        for row in ((0, 0), (0,), (3, -1), (-1, 3), (2, 0, 0)):
            with self.assertRaises(ValueError):
                idx.rank(row)
        for total in (-1, 5):
            idx = Index([2, 2], total)
            self.assertEqual(idx.count, 0)
            with self.assertRaises(ValueError):
                idx.rank((total, 0))
            with self.assertRaises(ValueError):
                idx.rank((0, total))
            with self.assertRaises(IndexError):
                idx.unrank(0)


if __name__ == "__main__":
    unittest.main()
