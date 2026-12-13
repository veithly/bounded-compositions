"""Exact lexicographic indexing of nonnegative tuples with caps and a fixed sum."""

from bisect import bisect_right
from math import comb


def _integer(x, label):
    if not isinstance(x, int) or isinstance(x, bool):
        raise TypeError(f"{label} must be an integer, not {type(x).__name__}")
    return int(x)


def _vector(xs, label):
    if isinstance(xs, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be an iterable of integers")
    return tuple(_integer(x, label) for x in xs)


def _dense(caps, target):
    # Row i is the cumulative count for suffix i, indexed by total.
    rows = [[1] * (target + 1)]
    for c in reversed(caps):
        prev = rows[-1]
        if c == 0:
            rows.append(prev)
            continue
        row = []
        acc = 0
        for s, value in enumerate(prev):
            acc += value
            if s > c:
                acc -= prev[s - c - 1]
            row.append(acc)
        rows.append(row)
    rows.reverse()
    return rows


def _sparse(caps, target):
    # Store coefficients of the numerator of each suffix generating function.
    # Terms beyond target cannot affect any query; zero caps cancel a denominator.
    terms = {0: 1}
    dim = 0
    rows = [(dim, ((0, 1),))]
    for c in reversed(caps):
        if c == 0:
            rows.append(rows[-1])
            continue
        dim += 1
        if c >= target:
            rows.append((dim, rows[-1][1]))
            continue
        updated = terms.copy()
        for k, value in terms.items():
            j = k + c + 1
            if j <= target:
                updated[j] = updated.get(j, 0) - value
                if updated[j] == 0:
                    del updated[j]
        terms = updated
        rows.append((dim, tuple(sorted(terms.items()))))
    rows.reverse()
    return rows


class BoundedCompositions:
    """Index tuples 0 <= x[i] <= capacities[i], sum(x) == total, in lex order."""

    __slots__ = ("_caps", "_total", "_target", "_flip", "_dense", "_rows", "_count")

    def __init__(self, capacities, total):
        self._caps = _vector(capacities, "capacities")
        if any(c < 0 for c in self._caps):
            raise ValueError("capacities must be nonnegative")
        self._total = _integer(total, "total")
        other = sum(self._caps) - self._total
        self._flip = other < self._total
        self._target = min(other, self._total)
        self._dense = (len(self._caps) + 1) * (self._target + 1) <= 1_000_000
        if self._target < 0:
            self._rows = []
            self._count = 0
            return
        build = _dense if self._dense else _sparse
        self._rows = build(self._caps, self._target)
        self._count = self._prefix(0, self._target) - self._prefix(0, self._target - 1)

    @property
    def count(self):
        """Number of valid tuples, as an arbitrary-precision integer."""
        return self._count

    def _prefix(self, i, s):
        if s < 0:
            return 0
        if self._dense:
            return self._rows[i][s]
        dim, terms = self._rows[i]
        count = 0
        for j, value in terms:
            if j > s:
                break
            count += value * comb(s - j + dim, dim)
        return count

    def rank(self, values):
        """Zero-based index of a valid tuple. Invalid tuples raise ValueError."""
        xs = _vector(values, "values")
        if not self._count or len(xs) != len(self._caps) or sum(xs) != self._total:
            raise ValueError("wrong tuple length or sum")
        s = self._target
        index = 0
        for i, (x, c) in enumerate(zip(xs, self._caps)):
            if not 0 <= x <= c:
                raise ValueError("coordinate outside its bounds")
            if self._flip:
                x = c - x
            index += self._prefix(i + 1, s) - self._prefix(i + 1, s - x)
            s -= x
        return self._count - 1 - index if self._flip else index

    def unrank(self, index):
        """Return the tuple at a zero-based index. Out of range raises IndexError."""
        index = _integer(index, "index")
        if not 0 <= index < self._count:
            raise IndexError("composition index out of range")
        if self._flip:
            index = self._count - 1 - index
        s = self._target
        result = []
        for i, c in enumerate(self._caps):
            # A first coordinate x corresponds to suffix sum s-x. Search the
            # cumulative suffix counts in reverse (largest suffix sum first).
            threshold = self._prefix(i + 1, s) - index
            if self._dense:
                t = bisect_right(self._rows[i + 1], threshold - 1, 0, s + 1)
            else:
                lo, hi = max(0, s - c), s
                while lo < hi:
                    mid = (lo + hi) // 2
                    if self._prefix(i + 1, mid) < threshold:
                        lo = mid + 1
                    else:
                        hi = mid
                t = lo
            x = s - t
            result.append(c - x if self._flip else x)
            index = self._prefix(i + 1, t) - threshold
            s = t
        return tuple(result)
