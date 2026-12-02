# Design notes

This document records why the code is shaped the way it is. The task had four
requirements; each maps to a part of the tree.

## 1. Two modes, each with its input and result semantics fixed first

The contracts live in `reprosum/modes.py` and are stated before any sharding
machinery. The key decision is the *result record*:

```
true_sum ≈ sum_q · 2**sum_e     with |true_sum − sum_q·2**sum_e| ≤ err_num·2**err_exp
value     = round_to_binary64(sum_q, sum_e)
```

Everything else follows from this pair being exact dyadics:

* `bit-exact` sets `err = 0`, so the representative *is* the exact sum. Any
  merge of exact representatives is still exact, so only the root rounds.
* `bounded` sets the representative to the compensated float result and a
  bound from Higham's compensated-summation bound. Merging adds
  representatives (exactly) and bounds (additively), plus half an ulp for the
  merge rounding.

If results were carried as floats only, two things would break:

1. `bit-exact` could not be shown invariant: float addition is not
   associative.
2. A shard could overflow from finite inputs (`1e308 + 1e308` in one shard
   but not another), and the overflowed `inf` cannot be cancelled at merge
   time. Carrying the exact dyadic makes overflow a property of *representation*
   at intermediate nodes, not of the data.

This is the reason for `sum_q/sum_e` in `SumResult` rather than a float.

### Special values

Both modes share one ladder (`modes.Tail`):

1. any NaN → canonical NaN (payloads and sign collapse);
2. both infinities → NaN;
3. one infinity sign → that infinity;
4. finite path.

Infinity inputs are counted, never inferred from a partial's value, so an
overflowed shard cannot masquerade as an infinity input. Signed zero follows
IEEE 754 §6.3: `-0.0` only when the input is non-empty and every input is
`-0.0`.

## 2. Modes wired into sharding and merging

`reprosum/merge.py` defines a `Plan` (cuts + tree shape + optional explicit
schedule) and two reducers. Shards are contiguous slices, so cuts alone
reproduce the partition.

Merge soundness is a one-line induction on the invariant above:

```
parent_sum   = a_sum + b_sum              (exact dyadic addition)
parent_err   = a_err + b_err + 0.5·ulp(v) (triangle inequality)
```

For `bit-exact`, `parent_err` stays 0. For `bounded` it grows with depth, which
is the reported cost of the mode. Either way the bound covers every tree
shape. The tests check this against exact rational sums for many shapes,
including a maximally lopsided tree.

Overflow policy is explicit rather than hidden:

* a **shard** whose Neumaier partial overflows while all inputs are finite
  falls back to exact accumulation and reports a half-ulp bound;
* a **merge** that overflows while carrying a non-zero bound sets
  `overflow_uncertain`; `error_ulps()` then returns `None` ("uncertified")
  instead of inventing a number. The absolute bound is still valid.

## 3. Replayable runner

`reprosum/inputs.py` has two input encodings. Generated streams use a
hand-rolled splitmix64 so the sequence does not depend on CPython's `random`
implementation; every spec carries a SHA-256 digest that is recomputed and
checked on materialisation. Explicit encodings store raw 64-bit words, which is
the only way to round-trip NaN payloads and distinguish `-0.0`.

`reprosum/runner.py` builds manifests and records. A record embeds the
manifest, the result as bits *and* as an exact dyadic, every shard result, the
realized schedule, and digests of both. Replay re-executes and compares:

* results and shards on **bit patterns**, never float `==` (which conflates
  `-0.0`/`0.0` and cannot compare NaNs);
* exact dyadics on integer strings.

`verify()` additionally recomputes the reference and checks the mode's
contract: equality of bits against the single-shard exact sum for `bit-exact`,
and for `bounded` the literal invariant `|true_sum − rep| ≤ err` and
`value = round(rep)`, where `true_sum` is the exact rational sum of the finite
inputs. It deliberately does *not* compare `rep` against `round(true_sum)`:
that differs from the exact sum by up to half an ulp and tests a different,
weaker property.

The runner is pure: no clocks or `id()`s enter a record. Concurrency is the one
place timing shapes *which* tree is built; the experiment records the realized
schedule, and replay of that schedule reproduces the result exactly.

## 4. Comparison: fixed tree vs dynamic preemption

`reprosum/concurrent.py` runs both strategies over the same inputs.

* **fixed**: all cuts fixed; barrier on every shard; balanced merge tree.
* **preemptive**: seeded re-sharding (random or largest-first) and eager
  merging of the two earliest-arrived ready nodes, overlapping with shard
  work in the process pool.

Shard summation is CPU-bound, so the pool uses processes; threads would show
no speedup under the GIL. The experiment (`experiments/compare_merge_strategies.py`)
reports, per cell:

* value bits and whether they equal the exact reference;
* actual absolute error and the declared bound, plus whether the bound holds;
* merge count and tree depth;
* shard wall time and merge wall time separately.

Scenarios include a **skewed** partition with one hot shard, which is the case
where dynamic splitting can beat a fixed tree. Results are in
`experiments/results.md`.

## Testing strategy

* `tests/test_binary64.py` — rounding checked against exact rationals with a
  `Decimal` assist, including overflow midpoint, subnormal ties, signed zero.
* `tests/test_modes_merge.py` — contracts and merge composition, random and
  adversarial inputs.
* `tests/corpus.py` + `tests/test_corpus.py` — 27 hand-derived cases, each
  expected bit pattern justified in prose; run flat, sharded, and lopsided.
* `tests/test_runner.py` — determinism, replay, tamper detection, concurrency,
  skew and split policies.

The corpus is deliberately small and explicit: it is the part a reviewer can
audit without trusting the implementation.

## Deliberate limitations

* The exact mode is exact, not fast: every shard keeps big integers. This is a
  reference implementation and a correctness anchor for the bounded mode.
* The bounded error model is a worst-case bound, not a measured error. For
  heavy cancellation the bound can be enormous in ulps while still valid in
  absolute terms; the report shows absolute error to avoid a misleading ratio.
* Host float semantics are used only for the Neumaier pass, which is
  documented to be reproducible per-platform for fixed plans. Exactness never
  depends on host rounding.
