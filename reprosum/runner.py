"""Replayable run manifests and the deterministic runner.

A *run* is fully described by a manifest: input specification, mode, partition,
merge schedule, and mode parameters.  ``run_manifest`` produces a *record*
(machine-readable JSON) that can be replayed bit-for-bit or verified:

* ``replay`` re-executes the manifest, reconstructing inputs from the spec
  (digest-checked) and the tree from numeric fields, and requires every value,
  bound, and schedule to match the record exactly.
* ``verify`` additionally recomputes the reference answer -- one shard, no
  intermediate rounding -- and checks the mode's contract against it.
* ``compare`` runs a plan list and reports cross-plan differences.

Records carry ``bit-exact`` results as raw 16-hex words; nothing is compared
through Python's ``==`` on floats, because ``-0.0 == 0.0`` and present NaNs are
not comparable.  Every comparison is on bit patterns or exact dyadics.

The runner is pure: no wall-clock values enter a record.  The concurrency
experiment produces its *schedule* from real timing and then records that
schedule, so replay is deterministic even though generation was not.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from . import binary64 as b64
from . import inputs as si
from . import merge as G
from . import modes as M

RECORD_VERSION = "reprosum.record/1"
MANIFEST_VERSION = "reprosum.manifest/1"


class ReplayError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Manifest construction
# --------------------------------------------------------------------------

def make_manifest(*, input_spec: dict, mode: str, plan: G.Plan,
                  description: str = "", extra: dict | None = None) -> dict:
    if mode not in M.VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    G.validate_plan_for_plan(plan)
    m = {
        "version": MANIFEST_VERSION,
        "mode": mode,
        "input": input_spec,
        "plan": plan.to_dict(),
    }
    if description:
        m["description"] = description
    if extra:
        m["extra"] = extra
    return m


def manifest_digest(manifest: dict) -> str:
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

@dataclass
class Run:
    manifest: dict
    record: dict


def run_manifest(manifest: dict) -> Run:
    """Execute a manifest once and capture a complete record."""
    mode = manifest.get("mode")
    if mode not in M.VALID_MODES:
        raise ValueError(f"manifest mode {mode!r} is not one of {M.VALID_MODES}")
    values, input_digest = si.materialize(manifest["input"])
    plan = G.Plan.from_dict(manifest["plan"])
    if plan.n_inputs != len(values):
        raise ReplayError(
            f"plan expects {plan.n_inputs} inputs, input spec has {len(values)}"
        )
    out = G.execute_plan(values, plan, mode)
    record = _build_record(manifest, plan, out, input_digest, len(values))
    return Run(manifest=manifest, record=record)


def _digest_record(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "record_digest"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _shard_record(r: M.SumResult) -> dict:
    d = r.to_dict()
    d["sum_q"] = str(r.sum_q)
    d["sum_e"] = r.sum_e
    d["err_num"] = str(r.err_num)
    d["err_exp"] = r.err_exp
    return d


def _build_record(manifest: dict, plan: G.Plan, out: G.RunOutput,
                  input_digest: str, n_inputs: int) -> dict:
    root = out.root
    rec = {
        "version": RECORD_VERSION,
        "manifest": manifest,
        "manifest_digest": manifest_digest(manifest),
        "input_digest": input_digest,
        "n_inputs": n_inputs,
        "result": {
            "value_bits": b64.format_word(root.value),
            "value_hex": "nan" if b64.is_nan(root.value) else root.value.hex(),
            "kind": b64.describe(root.value)["kind"],
            "error_ulps": _err(root.error_ulps()),
            "error_abs_hex": root.error_abs().hex(),
            "exact": root.is_exact,
            "overflow_uncertain": root.overflow_uncertain,
            "sum_q": str(root.sum_q),
            "sum_e": root.sum_e,
            "err_num": str(root.err_num),
            "err_exp": root.err_exp,
            "n_inputs": root.n_inputs,
            "special": {"nan": root.n_nan, "posinf": root.n_posinf,
                        "neginf": root.n_neginf},
            "zeros": {"negative": root.n_neg_zero, "positive": root.n_pos_zero,
                      "non_zero_finite": root.n_nonzero_finite},
        },
        "shards": [_shard_record(r) for r in out.shard_results],
        "schedule": [list(p) for p in out.schedule],
        "merges": out.merges,
        "n_shards": plan.n_shards,
    }
    rec["record_digest"] = _digest_record(rec)
    return rec


def _err(e) -> str:
    return "uncertified" if e is None else str(e)


# --------------------------------------------------------------------------
# Replay / verification
# --------------------------------------------------------------------------

_FLOAT_KEYS = {"value_bits", "value_hex", "kind", "error_ulps", "error_abs_hex",
               "exact", "overflow_uncertain", "sum_q", "sum_e", "err_num",
               "err_exp", "n_inputs", "special", "zeros"}


def _compare_subset(a: dict, b: dict, keys, path: str = "") -> list[str]:
    diffs = []
    for k in keys:
        av, bv = a.get(k), b.get(k)
        if av != bv:
            diffs.append(f"{path}{k}: recorded={av!r} replayed={bv!r}")
    return diffs


def replay(record: dict, *, strict: bool = True) -> Run:
    """Re-execute a record's manifest and check it reproduces exactly.

    ``strict`` also requires the record and manifest digests to verify, which
    catches tampering as well as nondeterminism.
    """
    manifest = record.get("manifest")
    if manifest is None:
        raise ReplayError("record has no embedded manifest")
    expected_md = record.get("manifest_digest")
    if strict and expected_md and manifest_digest(manifest) != expected_md:
        raise ReplayError("manifest digest does not match the record")
    run = run_manifest(manifest)
    diffs = _diff_records(record, run.record)
    if diffs:
        raise ReplayError("replay mismatch:\n  " + "\n  ".join(diffs))
    if strict:
        expected = record.get("record_digest")
        if expected and _digest_record(run.record) != expected:
            raise ReplayError("replayed record digest differs from recorded")
    return run


def _diff_records(a: dict, b: dict) -> list[str]:
    diffs = []
    if a.get("n_inputs") != b.get("n_inputs"):
        diffs.append(f"n_inputs: {a.get('n_inputs')} != {b.get('n_inputs')}")
    if a.get("input_digest") != b.get("input_digest"):
        diffs.append("input_digest differs (generator or platform nondeterminism)")
    diffs += _compare_subset(a.get("result", {}), b.get("result", {}),
                             sorted(_FLOAT_KEYS), "result.")
    if a.get("n_shards") != b.get("n_shards"):
        diffs.append(f"n_shards: {a.get('n_shards')} != {b.get('n_shards')}")
    if a.get("schedule") != b.get("schedule"):
        diffs.append("schedule differs")
    if a.get("merges") != b.get("merges"):
        diffs.append("merge count differs")
    sa, sb = a.get("shards", []), b.get("shards", [])
    if len(sa) != len(sb):
        diffs.append(f"shard count: {len(sa)} != {len(sb)}")
    else:
        for i, (x, y) in enumerate(zip(sa, sb)):
            for k in ("value_bits", "error_ulps", "sum_q", "sum_e",
                      "err_num", "err_exp", "n_inputs"):
                if x.get(k) != y.get(k):
                    diffs.append(f"shard[{i}].{k}: {x.get(k)!r} != {y.get(k)!r}")
    return diffs


def reference_value(values, mode: str) -> dict:
    """Best available reference answer for *values*.

    For ``bit-exact`` this is the single-shard exact sum (the contract's own
    definition).  For ``bounded`` it is the same value, which the bounded
    result must be within its bound of.
    """
    ref = M.sum_bit_exact(values)
    return {
        "value_bits": b64.format_word(ref.value),
        "value_hex": "nan" if b64.is_nan(ref.value) else ref.value.hex(),
        "kind": b64.describe(ref.value)["kind"],
    }


def verify(record: dict, *, strict: bool = True) -> dict:
    """Replay a record and check the mode contract against a reference run.

    Returns a report; raises only when replay itself fails.  Contract failures
    are reported as ``ok: False`` with reasons, because a bounded miss is a
    finding, not a crash.

    ``bit-exact`` is checked by bit equality with the exact single-shard sum.
    ``bounded`` is checked against the *literal* contract in
    :mod:`reprosum.modes`: ``|true_sum - sum_q*2**sum_e| <= err`` and
    ``value == round_to_binary64(sum_q, sum_e)``.
    """
    run = replay(record, strict=strict)
    values, _ = si.materialize(run.manifest["input"])
    mode = run.manifest["mode"]
    ref = reference_value(values, mode)
    result = run.record["result"]
    reasons = []
    if result["kind"] == "nan" or ref["kind"] == "nan":
        ok = result["kind"] == ref["kind"] == "nan"
        if not ok:
            reasons.append(f"NaN mismatch: result {result['kind']}, reference {ref['kind']}")
    elif mode == M.MODE_EXACT:
        ok = result["value_bits"] == ref["value_bits"]
        if not ok:
            reasons.append(f"bit-exact mismatch: {result['value_bits']} != {ref['value_bits']}")
    else:
        if ref["kind"] in ("posinf", "neginf"):
            # The inputs resolve to an infinity (an infinity input, or an exact
            # sum past the overflow midpoint).  The bounded value must agree.
            ok = result["kind"] == ref["kind"]
            if not ok:
                reasons.append(
                    f"infinity mismatch: {result['kind']} vs {ref['kind']}")
        else:
            fins = [v for v in values if b64.is_finite(v)]
            ok, reasons = _check_bound(run.record, fins)
    return {
        "ok": ok,
        "mode": mode,
        "reasons": reasons,
        "reference": ref,
        "result": result,
        "record_digest": run.record["record_digest"],
    }


def _all_negative_zero(fins) -> bool:
    return bool(fins) and all(b64.negative_zero(v) for v in fins)


def _check_bound(record: dict, fins) -> tuple[bool, list[str]]:
    """Check the *bounded* contract literally, against the exact dyadic sum.

    The contract is ``|true_sum - rep| <= err`` and ``value == round(rep)``
    (see :mod:`reprosum.modes`).  The reference here is the exact sum of the
    finite inputs as a dyadic ``(eq, ee)`` -- not its binary64 rounding.  Using
    the rounded value as the reference would test a different quantity (it
    differs from the exact sum by up to half an ulp and can hide a violation).
    """
    result = record["result"]
    if result["kind"] == "nan":
        return False, ["bounded result is NaN but the inputs resolve to a finite sum"]

    eq, ee = M.exact_accumulate(fins)
    rq, re = int(result["sum_q"]), int(result["sum_e"])
    en, ex = int(result["err_num"]), int(result["err_exp"])

    # Invariant on the representative: |true_sum - rep| <= err, exactly.
    diff = M.pair_add((eq, ee), (-rq, re))
    if diff[0] != 0:
        e = min(diff[1], ex)
        lv = abs(diff[0]) << (diff[1] - e)
        bv = en << (ex - e)
        if lv > bv:
            return False, [
                f"representative outside declared bound: "
                f"|true_sum - rep| = {abs(diff[0])}*2^{diff[1]} > "
                f"{en}*2^{ex}"
            ]

    # ``value`` must be exactly the rounding of the representative.
    expected = b64.round_to_binary64(rq, re,
                                     negative_zero=_all_negative_zero(fins))
    if b64.format_word(expected) != result["value_bits"]:
        return False, [
            f"value is not the rounding of the representative: "
            f"{result['value_bits']} != {b64.format_word(expected)}"
        ]
    return True, []


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------

def compare(manifests: list[dict]) -> dict:
    """Run every manifest and report cross-plan differences.

    The reference is the single-shard, no-merge run of the first manifest's
    inputs; each entry reports its result bits and, for ``bounded``, the
    actual distance from the exact reference in ulps and the declared bound.
    """
    if not manifests:
        raise ValueError("compare needs at least one manifest")
    runs = [run_manifest(m) for m in manifests]
    values, _ = si.materialize(manifests[0]["input"])
    ref = M.sum_bit_exact(values)
    ref_bits = b64.format_word(ref.value)
    entries = []
    for run in runs:
        r = run.record["result"]
        entry = {
            "description": run.manifest.get("description", ""),
            "mode": run.manifest["mode"],
            "shape": run.manifest["plan"]["shape"],
            "n_shards": run.record["n_shards"],
            "merges": run.record["merges"],
            "value_bits": r["value_bits"],
            "matches_reference_bits": r["value_bits"] == ref_bits,
            "error_ulps": r["error_ulps"],
            "record_digest": run.record["record_digest"],
        }
        if run.manifest["mode"] == M.MODE_BOUNDED and \
                r["kind"] not in ("nan", "posinf", "neginf"):
            diff = M.pair_add((int(r["sum_q"]), int(r["sum_e"])),
                              (-ref.sum_q, ref.sum_e))
            entry["actual_err_ulps"] = _ulps_of_pair(diff, r["value_bits"])
        entries.append(entry)
    return {
        "reference_bits": ref_bits,
        "reference_hex": "nan" if b64.is_nan(ref.value) else ref.value.hex(),
        "n_inputs": len(values),
        "entries": entries,
    }


def _ulps_of_pair(pair, value_bits: str):
    """Distance of an exact dyadic from a value, in ulps, as a float or None.

    Returns ``None`` when the ratio exceeds the finite float range, which is a
    legitimate outcome under heavy cancellation.
    """
    value = b64.parse_word(value_bits)
    if pair[0] == 0:
        return 0.0
    e = pair[1] - M.ulp_exp(value)
    try:
        if e > 1024:
            return None
        if e < -1100:
            return 0.0
        return float(abs(pair[0])) * (2.0 ** e)
    except OverflowError:  # pragma: no cover - guarded above
        return None


__all__ = [
    "RECORD_VERSION", "MANIFEST_VERSION", "ReplayError", "Run",
    "make_manifest", "manifest_digest", "run_manifest", "replay", "verify",
    "compare", "reference_value",
]
