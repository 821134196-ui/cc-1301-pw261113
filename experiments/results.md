# Fixed merge tree vs dynamic preemption — results

Machine: 12 logical cores (WSL2), CPython 3.11, `--workers 4`, process pool.
Full matrix: 3 distributions × 3 sizes (2k / 20k / 200k) × 3 shard counts
(4 / 16 / 64) × 3 seeds × 2 modes × 3 scenarios = 486 cells. Wall time 242 s.

Raw data: `results.json` (full), `results.csv` (flat), `results.txt` (summary).

## Headline

| | bit-exact | bounded |
|---|---|---|
| results equal to exact reference | **162 / 162** (both strategies) | 123 / 162 fixed, 120 / 162 preemptive |
| declared bound holds (strict) | **108 / 108** observed | **108 / 108** observed |
| total wall, balanced load | 19.00 s fixed vs 18.56 s preemptive | 14.98 s vs 14.56 s |
| total wall, skewed load | see below | see below |

`bit-exact` is invariant by construction — every cell in every scenario produced
the same bits as the single-shard exact reference. `bounded` need not match
bit-for-bit; the ones that differ do so within their declared bound.

The bound is checked **strictly, with no ulp slack**, against the quantity the
contract actually bounds: `|representative − exact_sum| / ulp`, evaluated as
exact rationals. (The earlier check compared `value` — which carries up to
half an ulp of final-rounding residue — against the bound and needed a `+1`
ulp tolerance; that was measuring the wrong quantity.) The bound held in all
432 cells where it was certifiable, with the worst representative error at
15.2% of the declared bound. Cells where the merge overflowed carry
`declared = "uncertified"` and are excluded, not counted as passes.

## The scenario split matters

Merging the whole matrix gives ratios near 1.0, which hides the structure:

| scenario (base / split policy) | bit-exact fixed → pre | bounded fixed → pre |
|---|---|---|
| balanced / random | 5.63 s → 6.57 s (**1.17×**) | 4.14 s → 5.32 s (**1.29×**) |
| skewed / random | 6.66 s → 6.38 s (0.96×) | 5.57 s → 5.24 s (0.94×) |
| skewed / largest | 6.71 s → 5.61 s (**0.84×**) | 5.28 s → 3.99 s (**0.76×**) |

Interpretation:

* **Balanced load.** Preemption only adds work: extra shards (more merges:
  8730 vs 6561 across the matrix), and greedy arrival-order merging builds a
  deeper, less balanced tree than the fixed halving tree. A fixed tree is the
  right default.
* **Skewed load with largest-first splitting.** One shard holds ~60% of the
  inputs. The fixed tree must wait for that straggler at its leaf depth;
  preemptive halving lets the hot shard's halves merge early and overlaps
  them with the rest of the run. That is a repeatable wall-time win — ~16–17%
  for `bit-exact`, ~24% for `bounded` — at the same result bits for
  `bit-exact` and within bound for `bounded`.

So the answer to "which is better" is conditional, and the runner reports the
condition rather than a single number.

## Error, in the units that matter

For `bit-exact`, every representative is exact, so `rep_error_ulps` is 0 and
the only error is the single final rounding: `|value − exact| ≤ 0.5 ulp` by
definition. The `actual_error_ulps` column (≤0.48 ulp across the matrix) is
that rounding residue, not a bound violation.

For `bounded`, absolute error is the honest measure. Under cancellation the
result can be ~1e2 while terms are ~1e283, so an ulp-normalised error becomes
astronomically large while the absolute bound is still tiny relative to the
terms and is still respected. `results.txt` therefore prints max absolute
error, and every cell records `bound_holds`. No cell violated its bound, and
`bound_holds` is strict: measured on the representative, with no ulp slack.

Merge depth costs bound: with `N` shards the per-merge half-ulp allowances add
up, which is why `bounded` error grows monotonically with shard count for a
fixed input. The exact mode pays nothing for tree shape; the bounded mode pays
predictably.

## What the numbers do **not** claim

* These timings are CPython-specific and dominated by big-integer work in the
  exact mode and by process-pool overhead at small sizes. They compare the two
  strategies, not the absolute speed of summation.
* At 2k inputs, pool startup dominates and ratios are noisy. The skewed/win
  is clear at 20k and 200k.
* "Throughput" here is end-to-end wall time. Merge-only time is reported
  separately and is a small fraction of the total (0.05–0.17 s per matrix
  run), because shard summation dominates.

## Reproduce

```bash
python3 experiments/compare_merge_strategies.py --workers 4 \
    --json experiments/results.json --csv experiments/results.csv
python3 experiments/compare_merge_strategies.py --quick   # ~1 s smoke
```
