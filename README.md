# reprosum

A replayable floating-point summation runner with two result contracts:

* **`bit-exact`** — the unique binary64 nearest-even rounding of the exact
  mathematical sum. Order-, partition-, and merge-shape-invariant.
* **`bounded`** — a compensated sum plus a *proven* absolute error bound that
  composes correctly through any merge tree. Reproducible bit-for-bit for a
  fixed plan, and plan-invariant up to the reported bound.

The runner records a complete manifest + record (JSON) that can be replayed
bit-for-bit or verified against an independent reference. Sharding and merging
are first-class, and a concurrency experiment compares a fixed merge tree with
dynamic (preemptive) merging for error and throughput.

Pure Python 3.9+, no third-party dependencies.

## Quick start

```bash
python3 -m unittest discover -s tests -v          # full test suite
python3 experiments/compare_merge_strategies.py --quick
python3 experiments/compare_merge_strategies.py --workers 4 \
    --json experiments/results.json --csv experiments/results.csv
```

## Modes

### `bit-exact`

Inputs: any binary64 — normals, subnormals, ±0, ±inf, and NaN with any payload
or sign — as Python floats or 16-hex-digit words. Result resolution:

1. any NaN → canonical NaN `0x7ff8000000000000`;
2. both infinity signs → NaN;
3. one infinity sign → that infinity;
4. otherwise the exact rational sum is rounded **once**, nearest-even, with
   IEEE overflow (to ±inf) and underflow (to ±0) rules;
5. a zero sum is `-0.0` iff the input is non-empty and every input is `-0.0`.

Because the exact sum is carried in arbitrary-precision integer/exponent form
until the root, the result does not depend on how inputs are partitioned or
how partial results are merged. This is verified against a `Fraction`/`Decimal`
oracle and across many merge shapes.

### `bounded`

Same special-value ladder, then a Neumaier compensated float sum. The result
also carries an exact absolute bound:

```
| value − exact_sum | ≤ err_num · 2**err_exp
```

derived from Higham's compensated bound with the exact `sum|x|`, plus half an
ulp for the final rounding. Merging sums children's representatives exactly
and adds bounds plus one half-ulp per merge level, so the bound holds for
**every** tree shape. Some classic traps handled explicitly:

* a shard whose float partial overflows while all inputs are finite falls back
  to exact accumulation for that shard;
* a shard that overflows and is later cancelled by a sibling stays correct,
  because representatives are exact dyadics, not floats;
* if a merge overflows while carrying a non-zero bound, the result is flagged
  `overflow_uncertain` and the ulp bound is reported as `uncertified` rather
  than guessed.

## Architecture

```
reprosum/
  binary64.py    explicit nearest-even rounding, bit I/O, subnormal/overflow
                 handling, NaN canonicalisation
  inputs.py      deterministic input specs: explicit hex/base64, or a
                 splitmix64 generator with a verified digest
  modes.py       the two contracts; SumResult carries sum_q/sum_e + err
  merge.py       Plan (cuts + shape + schedule), balanced/recorded trees,
                 exact and bounded merges
  runner.py      manifests, records, replay, verify, compare
  concurrent.py  process-pool shard execution, fixed vs preemptive merge,
                 skewed-load and split perturbations
experiments/
  compare_merge_strategies.py
tests/
  corpus.py        27 hand-derived exact cases
  test_binary64.py rounding primitives vs a Fraction oracle
  test_modes_merge.py contracts, merge composition, invariance
  test_corpus.py    corpus through flat/sharded/lopsided paths
  test_runner.py    manifests, replay, tamper detection, concurrency
```

### Replay model

A manifest fully determines a run:

```json
{
  "version": "reprosum.manifest/1",
  "mode": "bit-exact",
  "input": {"kind": "generated", "algorithm": "splitmix64/1",
            "distribution": "wide", "count": 2000, "seed": 12345,
            "digest": "sha256:..."},
  "plan": {"shape": "balanced", "n_inputs": 2000, "n_shards": 8,
           "cuts": [0, 250, 500, ...], "fan_in": 2}
}
```

A record adds the result (as bits and as an exact dyadic), per-shard results,
the realized merge schedule, and digests of both the manifest and the record.
`replay()` re-executes and requires exact equality; `verify()` additionally
checks the mode contract against an independent exact reference: bit equality
for `bit-exact`, and for `bounded` the literal documented invariant
`|true_sum − sum_q·2^sum_e| ≤ err` together with `value = round(rep)`, where
`true_sum` is the exact rational sum of the finite inputs (not its rounding).
No wall-clock value ever enters a replayable record: concurrent runs store
their realized *schedule*, so timing-dependent merge orders replay
deterministically.

## Concurrency experiment

`run_strategies_overlapped` executes two strategies over the same inputs:

* **fixed** — all cuts chosen up front; wait for every shard, then merge the
  balanced tree.
* **preemptive** — split large shards (random or largest-first), then merge
  each pair eagerly as results *arrive*, while other shards are still running.

Shard summation runs in a process pool (it is CPU-bound; threads would be
hidden by the GIL). Reported per cell: value bits, exact distance of the
representative from the exact sum (the quantity the declared bound covers),
whether the value equals the reference bit-for-bit, the declared bound and
whether it holds strictly (no ulp slack), merge counts, tree depth, and
separate shard/merge wall time.

Use `--workers N` for real parallel overlap. The `skewed` scenarios give the
fixed plan one hot shard — the case preemptive splitting is meant to exploit.
See `experiments/results.md` for a representative run.

## Guarantees and limits

* Correctness of rounding is validated against exact rational arithmetic; see
  `tests/test_binary64.py` and `tests/reference.py`.
* Bit-exact mode is **provably** invariant to sharding and merge order: every
  internal node keeps an exact dyadic.
* Bounded mode is only as good as its bound; the bound is conservative and
  grows with merge depth. It is a hard upper bound, not a statistical one.
* Python's `float` cannot represent `2**-1075`, so subnormal tie cases are
  built from integer words in tests rather than float literals.
* Performance is CPython-bound. The exact mode keeps big integers for every
  shard; it is exact by construction, not the fastest possible implementation.
