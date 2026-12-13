# bounded-compositions

Count, rank, and unrank integer tuples with a fixed sum and a separate upper bound for each coordinate. This is useful for indexing allocations without enumerating them, or sampling one uniformly by drawing a random index. Pure Python 3.9+, no dependencies.

```python
from bounded_compositions import BoundedCompositions

space = BoundedCompositions([2, 0, 3, 1], total=3)
assert space.count == 6
assert space.unrank(0) == (0, 0, 2, 1)
assert space.rank((1, 0, 2, 0)) == 3
assert space.unrank(5) == (2, 0, 1, 0)
```

Indices start at zero and follow ascending tuple order. Capacities must be nonnegative integers; the total may be any integer. Impossible totals give count zero. The empty tuple is the only allocation for an empty list of capacities and total zero. Nonintegers (including booleans) raise `TypeError`, invalid vectors raise `ValueError`, and out-of-range indices raise `IndexError`.

**How it works.** Complementing every coordinate reverses lexicographic order, so the index uses the smaller of the total and the unused capacity, called T. It counts suffixes with sum at most s, then uses differences of these counts for ranking and binary searches for unranking.

For up to one million table cells, a sliding sum builds cumulative counts in O(n(T + 1)) arithmetic operations and space. For bigger tables, sparse inclusion-exclusion combines equal shifts in the numerator of the generating function. It can handle very large T with few distinct shifts, but the number of shifts can grow exponentially in n. All counts use exact Python integers. Dense rank takes O(n) operations; dense unrank takes O(n log(T + 2)). In sparse mode each suffix query additionally sums binomial terms over its stored shifts.

Run `python3 -m unittest -v` in this directory. The tests include exhaustive comparisons against lexicographic Cartesian products and checks with 10^80 capacities.
