"""The two summation contracts: ``bit-exact`` and ``bounded``.

The contract for each mode is fixed *before* sharding is considered; the merge
layer composes shard results under exactly the same contract.

Input domain (both modes)
-------------------------
Any binary64 value: finite normals, subnormals, +-0.0, +-inf, and NaN with any
payload or sign.  Inputs are floats or 16-hex-digit bit patterns, so a negative
NaN or a payload-carrying NaN is expressible and stable.  Anything else is
rejected with ``TypeError`` rather than silently coerced; integer inputs are
not accepted because ``float(int)`` rounds on the host and would make the
recorded input ambiguous.  Input order is data: it is recorded and replayed.

Output record
-------------
Every result carries an *exact dyadic representative* ``sum_q * 2**sum_e`` and
an *absolute error bound* ``err_num * 2**err_exp`` with the invariant

    | true_sum - sum_q * 2**sum_e |  <=  err_num * 2**err_exp

where ``true_sum`` is the exact real sum of this shard's finite inputs.
``value`` is always ``round_to_binary64(sum_q, sum_e)``.  The invariant is what
makes merges sound: summing representatives is exact, and bound errors add.

``bit-exact``
-------------
``err`` is always zero: ``sum_q * 2**sum_e`` *is* the true sum.  Consequently
``value`` is the unique binary64 nearest-even rounding of the exact sum, and
the result is invariant under shard boundaries, intra-shard merge order, and
tree shape.  Resolution order:

1. any NaN input          -> canonical NaN (0x7ff8000000000000)
2. both infinities present -> canonical NaN
3. one infinity sign       -> that infinity
4. else exact rational sum rounded once, nearest-even, with IEEE overflow
   (to +-inf at the overflow midpoint and beyond) and underflow (to signed
   zero) rules
5. a zero sum is -0.0 iff the input is non-empty and *every* input is -0.0;
   all other zero sums are +0.0 (IEEE 754 6.3)

``bounded``
-----------
A shard computes a compensated (Neumaier) float partial ``c`` and takes
``sum_q * 2**sum_e = c``, i.e. the representative is the computed value
itself.  The bound is

    err = (2u + 2 n u**2) * sum|x_i|          with u = 2**-53

using the exact ``sum|x|``; this strictly dominates Higham's compensated bound
plus the final ``hi + lo`` rounding.  Merging adds the children's
representatives exactly and their bounds additively, plus half an ulp of the
merged value per merge rounding.  So the bound holds for *every* tree shape,
while ``value`` may vary between shapes within the bound.

``bounded`` is therefore reproducible bit-for-bit for a fixed plan, and
plan-invariant only up to the reported error.  ``bit-exact`` is invariant in
the stronger, bit-for-bit sense.

Overflow policy: a shard whose float partial overflows while all inputs are
finite falls back to exact accumulation for that shard and reports zero error
(the exact sum may still exceed binary64 range; then ``value`` is +-inf and it
is the correctly rounded result).  If a *merge* of finite-sourced nodes
overflows while carrying a non-zero bound, the result is flagged
``overflow_uncertain`` and ``error_ulps()`` returns ``None``: the bound cannot
be certified because the true sum may sit just below the overflow threshold.
No value is claimed exact in that case.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import binary64 as b64

MODE_EXACT = "bit-exact"
MODE_BOUNDED = "bounded"
VALID_MODES = (MODE_EXACT, MODE_BOUNDED)

U_ROUNDOFF = 2.0 ** -53  # binary64 unit roundoff


# --------------------------------------------------------------------------
# Exact dyadic helpers
# --------------------------------------------------------------------------
# A dyadic is (num, exp) meaning num * 2**exp.  Sums carry any sign; bounds
# always have num >= 0.

def pair_add(p, q):
    """Exact dyadic addition."""
    na, ea = p
    nb, eb = q
    if na == 0:
        return nb, eb
    if nb == 0:
        return na, ea
    e = min(ea, eb)
    return na * (1 << (ea - e)) + nb * (1 << (eb - e)), e


def ceil_pair(num: int, exp: int) -> int:
    """ceil(num * 2**exp) exactly (num >= 0)."""
    if num == 0:
        return 0
    if exp >= 0:
        return num << exp
    return -((-num) >> -exp)


def ulp_exp(x: float) -> int:
    """Exponent e with ``ulp(x) == 2**e`` in binary64."""
    if b64.is_inf(x):
        return 971
    if x == 0.0 or b64.is_nan(x):
        return -1074
    exp_field = (b64.bits(x) >> 52) & 0x7FF
    if exp_field == 0:
        return -1074
    return exp_field - 1075


def pair_to_float(num: int, exp: int) -> float:
    """Nearest float to ``num * 2**exp``, saturating on overflow."""
    return b64.round_to_binary64(num, exp)


# --------------------------------------------------------------------------
# Result record
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SumResult:
    """One shard's or one tree node's contribution under a mode.

    Invariant: ``value == round_to_binary64(sum_q, sum_e)`` and
    ``|true_sum - sum_q * 2**sum_e| <= err_num * 2**err_exp``.
    """

    value: float
    mode: str
    n_inputs: int = 0
    n_nan: int = 0
    n_posinf: int = 0
    n_neginf: int = 0
    n_neg_zero: int = 0
    n_pos_zero: int = 0
    n_nonzero_finite: int = 0
    sum_q: int = 0
    sum_e: int = 0
    err_num: int = 0
    err_exp: int = 0
    abs_q: int = 0
    abs_e: int = 0
    detail: dict = field(default_factory=dict)

    @property
    def has_special(self) -> bool:
        return bool(self.n_nan or self.n_posinf or self.n_neginf)

    @property
    def is_exact(self) -> bool:
        return self.err_num == 0

    @property
    def overflow_uncertain(self) -> bool:
        return bool(self.detail.get("overflow_uncertain"))

    def error_ulps(self) -> int | None:
        """ceil(err / ulp(value)); None when it cannot be certified.

        ``None`` only for an overflowed merge that still carries a non-zero
        bound.  Hard cancellation can make the integer legitimately huge.
        """
        if self.err_num == 0:
            return 0
        if not b64.is_finite(self.value):
            return None
        return max(0, ceil_pair(self.err_num, self.err_exp - ulp_exp(self.value)))

    def error_abs(self) -> float:
        """Absolute bound as a float (may overflow to inf); for reporting."""
        return pair_to_float(self.err_num, self.err_exp)

    def to_dict(self, *, with_exact: bool = False) -> dict:
        d = {
            "value_bits": b64.format_word(self.value),
            "value_hex": _hex(self.value),
            "kind": b64.describe(self.value)["kind"],
            "mode": self.mode,
            "n_inputs": self.n_inputs,
            "special": {"nan": self.n_nan, "posinf": self.n_posinf,
                        "neginf": self.n_neginf},
            "zeros": {"negative": self.n_neg_zero, "positive": self.n_pos_zero,
                      "non_zero_finite": self.n_nonzero_finite},
            "exact": self.is_exact,
            "overflow_uncertain": self.overflow_uncertain,
            "error_ulps": _err_ulps_str(self.error_ulps()),
            "error_abs_hex": self.error_abs().hex(),
            "detail": self.detail,
        }
        if with_exact:
            d["sum_q"] = str(self.sum_q)
            d["sum_e"] = self.sum_e
            d["err_num"] = str(self.err_num)
            d["err_exp"] = self.err_exp
        return d


def _err_ulps_str(e) -> str:
    return "uncertified" if e is None else str(e)


def _hex(x: float) -> str:
    return "nan" if b64.is_nan(x) else x.hex()


# --------------------------------------------------------------------------
# Classification and the special-value ladder
# --------------------------------------------------------------------------

class Tail:
    """Classifies inputs and resolves NaN/infinity cases."""

    __slots__ = ("n_nan", "n_posinf", "n_neginf", "n_neg_zero", "n_pos_zero",
                 "n_nonzero", "finite")

    def __init__(self):
        self.n_nan = self.n_posinf = self.n_neginf = 0
        self.n_neg_zero = self.n_pos_zero = self.n_nonzero = 0
        self.finite: list[float] = []

    def feed(self, values) -> None:
        for x in values:
            if b64.is_nan(x):
                self.n_nan += 1
            elif b64.is_inf(x):
                if x > 0:
                    self.n_posinf += 1
                else:
                    self.n_neginf += 1
            else:
                self.finite.append(x)
                if x == 0.0:
                    if b64.negative_zero(x):
                        self.n_neg_zero += 1
                    else:
                        self.n_pos_zero += 1
                else:
                    self.n_nonzero += 1

    def special(self) -> float | None:
        if self.n_nan:
            return b64.NAN
        if self.n_posinf and self.n_neginf:
            return b64.NAN
        if self.n_posinf:
            return b64.POS_INF
        if self.n_neginf:
            return b64.NEG_INF
        return None

    def exact_abs(self) -> tuple[int, int]:
        acc = (0, 0)
        for x in self.finite:
            q, e = b64.decompose(x)
            acc = pair_add(acc, (abs(q), e))
        return acc

    def counts(self) -> dict:
        return dict(n_neg_zero=self.n_neg_zero, n_pos_zero=self.n_pos_zero,
                    n_nonzero_finite=self.n_nonzero)


def _special_result(value: float, mode: str, tail: Tail, n: int) -> SumResult:
    return SumResult(
        value=value, mode=mode, n_inputs=n,
        n_nan=tail.n_nan, n_posinf=tail.n_posinf, n_neginf=tail.n_neginf,
        detail={"resolved": "special"}, **tail.counts()
    )


def exact_accumulate(finite) -> tuple[int, int]:
    """Exact sum of finite values as ``(q, e)`` with ``sum == q * 2**e``."""
    acc = (0, 0)
    for x in finite:
        q, e = b64.decompose(x)
        acc = pair_add(acc, (q, e))
    return acc


def _zero_sign(tail: Tail) -> bool:
    """True iff every finite input was -0.0 (and there was at least one)."""
    n = len(tail.finite)
    return n > 0 and tail.n_neg_zero == n and tail.n_nonzero == 0


# --------------------------------------------------------------------------
# bit-exact
# --------------------------------------------------------------------------

def sum_bit_exact(values) -> SumResult:
    values = list(values)
    tail = Tail()
    tail.feed(values)
    special = tail.special()
    if special is not None:
        return _special_result(special, MODE_EXACT, tail, len(values))

    q, e = exact_accumulate(tail.finite)
    value = b64.round_to_binary64(q, e, negative_zero=_zero_sign(tail))
    aq, ae = tail.exact_abs()
    return SumResult(
        value=value, mode=MODE_EXACT, n_inputs=len(values),
        sum_q=q, sum_e=e, err_num=0, err_exp=0, abs_q=aq, abs_e=ae,
        detail={"resolved": "exact"}, **tail.counts()
    )


# --------------------------------------------------------------------------
# bounded
# --------------------------------------------------------------------------

def neumaier(values) -> tuple[float, float]:
    """Compensated accumulation: ``hi + lo`` approximates the exact sum."""
    hi = 0.0
    lo = 0.0
    for x in values:
        t = hi + x
        if abs(hi) >= abs(x):
            lo += (hi - t) + x
        else:
            lo += (x - t) + hi
        hi = t
    return hi, lo


def sum_bounded(values) -> SumResult:
    values = list(values)
    tail = Tail()
    tail.feed(values)
    special = tail.special()
    if special is not None:
        return _special_result(special, MODE_BOUNDED, tail, len(values))

    aq, ae = tail.exact_abs()
    n = len(tail.finite)
    counts = tail.counts()

    if n == 0:
        return SumResult(value=0.0, mode=MODE_BOUNDED, n_inputs=len(values),
                         abs_q=0, abs_e=0, detail={"resolved": "bounded"},
                         **counts)
    if tail.n_nonzero == 0:
        value = b64.round_to_binary64(0, 0, negative_zero=_zero_sign(tail))
        return SumResult(value=value, mode=MODE_BOUNDED, n_inputs=len(values),
                         sum_q=0, sum_e=0, err_num=0, err_exp=0,
                         abs_q=aq, abs_e=ae,
                         detail={"resolved": "bounded"}, **counts)

    hi, lo = neumaier(tail.finite)
    cand = hi + lo
    if not b64.is_finite(cand):
        # The float partial overflowed although every input is finite.  Fall
        # back to the exact partial.  ``value`` is the correctly rounded exact
        # sum, so the only error is that rounding: half an ulp of the result.
        q, e = exact_accumulate(tail.finite)
        value = b64.round_to_binary64(q, e)
        if b64.is_finite(value):
            err = _half_ulp_pair(value)
        else:
            err = (1, 970)  # 2**970: half the gap at the overflow boundary
        details = {"resolved": "bounded", "accumulator": "exact-fallback",
                   "overflow": not b64.is_finite(value)}
        return SumResult(
            value=value, mode=MODE_BOUNDED, n_inputs=len(values),
            sum_q=q, sum_e=e, err_num=err[0], err_exp=err[1],
            abs_q=aq, abs_e=ae, detail=details, **counts
        )

    if cand == 0.0:
        cand = 0.0  # normalise -0.0 left by cancellation
    sq, se = b64.decompose(cand)

    if tail.n_nonzero == 1:
        # A single non-zero term plus zeros: the exact sum is that term, so
        # the compensated value is exact and the true bound is zero.
        exact = next(x for x in tail.finite if x != 0.0)
        if b64.bits(exact) == b64.bits(cand):
            return SumResult(
                value=cand, mode=MODE_BOUNDED, n_inputs=len(values),
                sum_q=sq, sum_e=se, err_num=0, err_exp=0,
                abs_q=aq, abs_e=ae,
                detail={"resolved": "bounded", "accumulator": "neumaier"},
                **counts,
            )

    err = _neumaier_error_pair(n, aq, ae)
    return SumResult(
        value=cand, mode=MODE_BOUNDED, n_inputs=len(values),
        sum_q=sq, sum_e=se, err_num=err[0], err_exp=err[1],
        abs_q=aq, abs_e=ae,
        detail={"resolved": "bounded", "accumulator": "neumaier"}, **counts
    )


def _half_ulp_pair(value: float) -> tuple[int, int]:
    """Exact 0.5 * ulp(value) as a dyadic; (0, 0) for non-finite values."""
    if not b64.is_finite(value):
        return 0, 0
    return 1, max(ulp_exp(value) - 1, -1075)


def _neumaier_error_pair(n: int, aq: int, ae: int) -> tuple[int, int]:
    """``(2u + 2 n u**2) * sum|x|`` exactly, as ``(num, exp)``.

    ``2u = 2**-52`` and ``2 n u**2 = n * 2**-105``, so
    ``err = aq * (2**53 + n) * 2**(ae - 105)``.
    """
    if aq == 0:
        return 0, 0
    return aq * ((1 << 53) + n), ae - 105


def contribute(values, mode: str) -> SumResult:
    if mode == MODE_EXACT:
        return sum_bit_exact(values)
    if mode == MODE_BOUNDED:
        return sum_bounded(values)
    raise ValueError(f"unknown mode {mode!r}; expected one of {VALID_MODES}")


__all__ = [
    "MODE_EXACT", "MODE_BOUNDED", "VALID_MODES", "U_ROUNDOFF", "SumResult",
    "Tail", "sum_bit_exact", "sum_bounded", "contribute", "exact_accumulate",
    "neumaier", "pair_add", "ceil_pair", "ulp_exp",
    "pair_to_float",
]
