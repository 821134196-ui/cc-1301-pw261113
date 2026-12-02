"""Shard planning and merging.

A *plan* fixes the partition of the input sequence into shards and the shape of
the merge tree.  A *run* is a plan applied to a mode.

Shards are contiguous slices of the input in input order; the plan records cut
points, so it replays without reference to input content.  Tree shapes:

``balanced``
    A deterministic bottom-up binary tree over shard results, in index order.
    Merge order is a pure function of shard count and fan-in.

``recorded``
    An explicit merge schedule of ``(left, right)`` node ids.  Ids are leaves
    ``0..n_shards-1`` first, then one new id per merge in schedule order.  An
    opportunistic (timing-driven) run records its actual schedule here, so its
    order replays exactly.

How merging preserves each mode
-------------------------------
Every :class:`~reprosum.modes.SumResult` obeys

    | true_sum - sum_q * 2**sum_e | <= err_num * 2**err_exp
    value == round_to_binary64(sum_q, sum_e)

Merging two nodes sums their representatives exactly, adds their absolute
bounds, and adds ``0.5 ulp(value)`` for the single rounding at this node.  By
the triangle inequality the invariant holds for the parent.  Hence:

* ``bit-exact``: every bound is zero, so representatives are exact and only
  the root's rounding matters.  Tree shape is provably irrelevant.
* ``bounded``: each merge contributes at most half an ulp, so the bound grows
  with the number of levels -- the expected, and reported, trade-off.

A resolved special (NaN/inf *input*) anywhere resolves the whole tree; it is
decided from input counts, never from a possibly-overflowed partial.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import binary64 as b64
from . import modes
from .modes import SumResult


class PlanError(ValueError):
    pass


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Plan:
    """Partition plus merge schedule, fully replayable from numeric fields."""

    cuts: tuple[int, ...]
    n_inputs: int
    shape: str = "balanced"     # "balanced" | "recorded"
    fan_in: int = 2
    schedule: tuple[tuple[int, int], ...] = ()
    label: str = ""

    def __post_init__(self):
        if self.n_inputs < 0:
            raise PlanError("n_inputs must be non-negative")
        if tuple(self.cuts) != tuple(sorted(set(self.cuts))):
            raise PlanError("cuts must be strictly increasing")
        if self.n_inputs:
            if not self.cuts or self.cuts[0] != 0 or self.cuts[-1] != self.n_inputs:
                raise PlanError("cuts must start at 0 and end at n_inputs")
        elif self.cuts not in ((), (0,)):
            raise PlanError("empty input takes no cuts")
        if self.shape not in ("balanced", "recorded"):
            raise PlanError(f"unknown shape {self.shape!r}")
        if self.shape == "balanced" and self.fan_in < 2:
            raise PlanError("fan_in must be >= 2")
        if self.shape == "recorded" and not self.schedule and self.n_shards > 1:
            raise PlanError("recorded shape requires a non-empty schedule")

    @property
    def n_shards(self) -> int:
        return len(self.cuts) - 1

    def shard_ranges(self) -> list[tuple[int, int]]:
        return [(self.cuts[i], self.cuts[i + 1]) for i in range(self.n_shards)]

    def to_dict(self) -> dict:
        d = {
            "shape": self.shape,
            "n_inputs": self.n_inputs,
            "n_shards": self.n_shards,
            "cuts": list(self.cuts),
            "fan_in": self.fan_in,
        }
        if self.schedule:
            d["schedule"] = [list(p) for p in self.schedule]
        if self.label:
            d["label"] = self.label
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        return cls(
            cuts=tuple(int(x) for x in d["cuts"]),
            n_inputs=int(d["n_inputs"]),
            shape=d.get("shape", "balanced"),
            fan_in=int(d.get("fan_in", 2)),
            schedule=tuple((int(a), int(b)) for a, b in d.get("schedule", ())),
            label=d.get("label", ""),
        )


def balanced_cuts(n: int, n_shards: int) -> tuple[int, ...]:
    """Even contiguous partition of ``range(n)`` into ``n_shards`` pieces.

    Remainders go to the earliest shards, so this depends only on
    ``(n, n_shards)``.
    """
    if n_shards < 0:
        raise PlanError("n_shards must be non-negative")
    if n == 0:
        return ()
    if n_shards == 0:
        raise PlanError("non-empty input needs at least one shard")
    n_shards = min(n_shards, n)
    base, rem = divmod(n, n_shards)
    cuts = [0]
    for i in range(n_shards):
        cuts.append(cuts[-1] + base + (1 if i < rem else 0))
    return tuple(cuts)


def make_plan(n: int, n_shards: int, *, shape: str = "balanced",
              fan_in: int = 2, cuts=None, schedule=None,
              label: str = "") -> Plan:
    c = tuple(cuts) if cuts is not None else balanced_cuts(n, n_shards)
    return Plan(cuts=c, n_inputs=n, shape=shape, fan_in=fan_in,
                schedule=tuple(tuple(p) for p in (schedule or ())), label=label)


def balanced_schedule(n_leaves: int, fan_in: int = 2) -> list[tuple[int, int]]:
    """Deterministic bottom-up schedule over leaves ``0..n_leaves-1``.

    Ids: leaves are ``0..n_leaves-1``; each merge appends the next id.  A k-ary
    layer is reduced pairwise left-to-right; single leftover nodes carry to the
    next layer.
    """
    if fan_in < 2:
        raise PlanError("fan_in must be >= 2")
    if n_leaves <= 1:
        return []
    schedule: list[tuple[int, int]] = []
    layer = list(range(n_leaves))
    next_id = n_leaves
    while len(layer) > 1:
        nxt: list[int] = []
        for i in range(0, len(layer), fan_in):
            group = layer[i:i + fan_in]
            cur = group[0]
            for other in group[1:]:
                schedule.append((cur, other))
                cur = next_id
                next_id += 1
            nxt.append(cur)
        layer = nxt
    return schedule


def validate_schedule(n_leaves: int, schedule) -> int:
    """Return the root node id; raise if ``schedule`` is not a valid reduction."""
    alive = set(range(n_leaves))
    nxt = n_leaves
    merges = 0
    for pair in schedule:
        if len(pair) != 2:
            raise PlanError("each schedule step must be a pair")
        a, b = pair
        if a == b:
            raise PlanError("cannot merge a node with itself")
        if a not in alive or b not in alive:
            raise PlanError(f"schedule uses unknown or consumed node in {a},{b}")
        alive.discard(a)
        alive.discard(b)
        alive.add(nxt)
        nxt += 1
        merges += 1
    if n_leaves == 0:
        if schedule:
            raise PlanError("schedule given for empty input")
        return -1
    if n_leaves == 1:
        if schedule:
            raise PlanError("schedule given for a single shard")
        return 0
    if merges != n_leaves - 1 or len(alive) != 1:
        raise PlanError(f"schedule must reduce {n_leaves} shards to one root")
    return alive.pop()


def validate_plan_for_plan(plan: Plan) -> None:
    if plan.shape == "recorded":
        validate_schedule(plan.n_shards, plan.schedule)


# --------------------------------------------------------------------------
# Merge operations
# --------------------------------------------------------------------------

def _tree_common(a: SumResult, b: SumResult, mode: str) -> dict:
    return dict(
        mode=mode, n_inputs=a.n_inputs + b.n_inputs,
        n_nan=a.n_nan + b.n_nan,
        n_posinf=a.n_posinf + b.n_posinf,
        n_neginf=a.n_neginf + b.n_neginf,
        n_neg_zero=a.n_neg_zero + b.n_neg_zero,
        n_pos_zero=a.n_pos_zero + b.n_pos_zero,
        n_nonzero_finite=a.n_nonzero_finite + b.n_nonzero_finite,
    )


def _special_from_common(common: dict) -> float | None:
    if common["n_nan"]:
        return b64.NAN
    if common["n_posinf"] and common["n_neginf"]:
        return b64.NAN
    if common["n_posinf"]:
        return b64.POS_INF
    if common["n_neginf"]:
        return b64.NEG_INF
    return None


def _all_negative_zero(common: dict) -> bool:
    n = common["n_inputs"]
    return n > 0 and common["n_neg_zero"] == n


def _round_node(sum_q: int, sum_e: int, common: dict) -> float:
    return b64.round_to_binary64(
        sum_q, sum_e, negative_zero=_all_negative_zero(common)
    )


def merge_pair(a: SumResult, b: SumResult, mode: str) -> SumResult:
    if mode == modes.MODE_EXACT:
        return merge_exact_pair(a, b)
    if mode == modes.MODE_BOUNDED:
        return merge_bounded_pair(a, b)
    raise PlanError(f"unknown mode {mode!r}")


def merge_exact_pair(a: SumResult, b: SumResult) -> SumResult:
    """Merge under bit-exact: representatives are exact, errors stay zero."""
    if a.err_num or b.err_num:  # pragma: no cover - internal invariant
        raise PlanError("bit-exact merge received a node with non-zero error")
    common = _tree_common(a, b, modes.MODE_EXACT)
    special = _special_from_common(common)
    if special is not None:
        return SumResult(value=special, detail={"resolved": "special"}, **common)
    q, e = modes.pair_add((a.sum_q, a.sum_e), (b.sum_q, b.sum_e))
    aq, ae = modes.pair_add((a.abs_q, a.abs_e), (b.abs_q, b.abs_e))
    return SumResult(
        value=_round_node(q, e, common),
        sum_q=q, sum_e=e, err_num=0, err_exp=0, abs_q=aq, abs_e=ae,
        detail={"resolved": "exact", "merged": True}, **common
    )


def merge_bounded_pair(a: SumResult, b: SumResult) -> SumResult:
    """Merge under bounded: representatives add exactly, bounds add."""
    common = _tree_common(a, b, modes.MODE_BOUNDED)
    special = _special_from_common(common)
    if special is not None:
        return SumResult(value=special, detail={"resolved": "special"}, **common)

    q, e = modes.pair_add((a.sum_q, a.sum_e), (b.sum_q, b.sum_e))
    value = _round_node(q, e, common)
    aq, ae = modes.pair_add((a.abs_q, a.abs_e), (b.abs_q, b.abs_e))
    err = modes.pair_add((a.err_num, a.err_exp), (b.err_num, b.err_exp))
    details = {"resolved": "bounded", "merged": True}
    if b64.is_inf(value):
        # The representative is outside binary64.  Whether the *true* sum is
        # also outside depends on the accumulated bound, so the rounding
        # allowance is unknown and the result is flagged uncertain (absolute
        # bound still holds, but it cannot be restated in ulps).
        if err[0] != 0:
            details["overflow_uncertain"] = True
        if a.err_num == 0 and b.err_num == 0:
            # Both sides exact: the infinity is the correctly rounded answer.
            details["overflow"] = True
    else:
        err = modes.pair_add(err, _half_ulp_pair(value))
    return SumResult(
        value=value, sum_q=q, sum_e=e, err_num=err[0], err_exp=err[1],
        abs_q=aq, abs_e=ae, detail=details, **common
    )


def _half_ulp_pair(value: float) -> tuple[int, int]:
    """Exact 0.5 * ulp(value) as a dyadic; for infinity, half the gap at the
    overflow boundary (2**970)."""
    if b64.is_inf(value):
        return 1, 970
    if b64.is_nan(value):
        return 0, 0
    return 1, max(modes.ulp_exp(value) - 1, -1075)


# --------------------------------------------------------------------------
# Executing a plan
# --------------------------------------------------------------------------

@dataclass
class RunOutput:
    root: SumResult
    shard_results: list[SumResult]
    schedule: tuple[tuple[int, int], ...]
    plan: Plan

    @property
    def merges(self) -> int:
        return len(self.schedule)


def execute_plan(values, plan: Plan, mode: str, *, shard_runner=None) -> RunOutput:
    """Run *plan* over *values* under *mode*.

    ``shard_runner(lo, hi, chunk) -> SumResult`` may override per-shard
    execution; the concurrent driver uses it.  The reduction path is shared
    with replay.
    """
    values = list(values)
    if len(values) != plan.n_inputs:
        raise PlanError(f"plan expects {plan.n_inputs} inputs, got {len(values)}")
    shards: list[SumResult] = []
    for lo, hi in plan.shard_ranges():
        if shard_runner is None:
            shards.append(modes.contribute(values[lo:hi], mode))
        else:
            shards.append(shard_runner(lo, hi, values[lo:hi]))
    return _reduce_shards(shards, plan, mode)


def _reduce_shards(shards: list[SumResult], plan: Plan, mode: str) -> RunOutput:
    if not shards:
        root = modes.contribute([], mode)
        return RunOutput(root, shards, (), plan)
    if plan.shape == "balanced":
        schedule = tuple(balanced_schedule(len(shards), plan.fan_in))
    else:
        schedule = tuple(plan.schedule)
    validate_schedule(len(shards), schedule)
    nodes = list(shards)
    for a, b in schedule:
        nodes.append(merge_pair(nodes[a], nodes[b], mode))
    return RunOutput(nodes[-1], shards, schedule, plan)


def reduce_with_schedule(shards: list[SumResult], schedule, mode: str,
                         plan: Plan) -> RunOutput:
    """Reduce precomputed shard results with an explicit schedule (replay)."""
    schedule = tuple(tuple(p) for p in schedule)
    validate_schedule(len(shards), schedule)
    nodes = list(shards)
    for a, b in schedule:
        nodes.append(merge_pair(nodes[a], nodes[b], mode))
    root = nodes[-1] if nodes else modes.contribute([], mode)
    return RunOutput(root, list(shards), schedule, plan)


__all__ = [
    "Plan", "PlanError", "make_plan", "balanced_cuts", "balanced_schedule",
    "validate_schedule", "validate_plan_for_plan", "merge_exact_pair",
    "merge_bounded_pair", "merge_pair", "execute_plan", "reduce_with_schedule",
    "RunOutput",
]
