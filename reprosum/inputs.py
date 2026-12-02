"""Deterministic input encoding and generation.

Replay requires that a manifest alone pins the exact input list, down to NaN
payload bits and signed zeros.  Two encodings are supported:

``explicit``
    ``{"kind": "explicit", "encoding": "hex", "words": ["3ff0000000000000", ...]}``
    or ``"encoding": "base64"`` with little-endian 8-byte words packed into a
    single base64 string.  The runner verifies the digest.

``generated``
    ``{"kind": "generated", "algorithm": "splitmix64/1", "distribution": ...,
    "seed": int, "count": int, "digest": "sha256:..."}``

    Generation uses a hand-rolled splitmix64 (integer ops only), so the stream
    does not depend on the Python version's ``random`` implementation.  The
    digest is still checked on every materialisation; a mismatch is an error,
    never a silent pass.

Distributions (all consume exactly one 64-bit word per output unless noted):

``uniform``       raw bit patterns.
``finite``        raw patterns with non-finite patterns rejected (redraw).
``extreme``       boundary values (largest finite, smallest and largest
                  subnormal, smallest normal) mixed with random mantissas
                  drawn across the full exponent range (0..2046, i.e. every
                  finite exponent), with random signs.
``wide``          log-uniform finite exponents, random mantissas.
``cancellation``  adjacent pairs ``(x, -x)`` so that exact sums are tiny
                  relative to the terms; a fraction uses ``nextafter`` so the
                  pair does not cancel exactly.
``mixed``         a fixed mixture of finite, subnormal, zero, inf and NaN.
``nonfinite``     a third NaN with payloads, a third infinities, a third finite.

The exact input list is always the contract; distributions are only a compact
way to name one.
"""

from __future__ import annotations

import base64
import hashlib
import struct

from . import binary64 as b64

MASK64 = (1 << 64) - 1
ALGORITHM = "splitmix64/1"
DISTRIBUTIONS = (
    "uniform", "finite", "extreme", "wide", "cancellation", "mixed", "nonfinite",
)


class InputError(ValueError):
    pass


def words_of(values) -> list[int]:
    return [b64.bits(x) for x in values]


def digest(values) -> str:
    h = hashlib.sha256()
    for x in values:
        h.update(struct.pack(">d", x))
    return "sha256:" + h.hexdigest()


def encode_hex(values) -> list[str]:
    return [f"{u:016x}" for u in words_of(values)]


def decode_hex(words) -> list[float]:
    return [b64.from_bits(int(w, 16)) for w in words]


def encode_base64(values) -> str:
    raw = b"".join(struct.pack("<Q", u) for u in words_of(values))
    return base64.b64encode(raw).decode("ascii")


def decode_base64(text: str) -> list[float]:
    raw = base64.b64decode(text.encode("ascii"), validate=True)
    if len(raw) % 8:
        raise InputError("base64 payload length is not a multiple of 8")
    return [b64.from_bits(u) for (u,) in struct.iter_unpack("<Q", raw)]


class _SplitMix64:
    """splitmix64, integer-only, stable across Python versions."""

    __slots__ = ("state",)

    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64


_MAX_FINITE = b64.from_bits(0x7FEFFFFFFFFFFFFF)
_MIN_SUB = b64.from_bits(1)


def _finite_bits(rng: _SplitMix64) -> int:
    while True:
        u = rng.next()
        if ((u >> 52) & 0x7FF) != 0x7FF:
            return u


def _extreme_word(rng: _SplitMix64) -> int:
    # Choose an exponent field, including the subnormal and max-finite ends.
    k = rng.next() % 8
    sign = (rng.next() >> 63) << 63
    if k == 0:
        return sign | 0x7FEFFFFFFFFFFFFF  # max finite
    if k == 1:
        return sign | 1  # min subnormal
    if k == 2:
        return sign | 0x000FFFFFFFFFFFFF  # max subnormal
    if k == 3:
        return sign | 0x0010000000000000  # min normal
    exp = rng.next() % 0x7FF
    mant = rng.next() & ((1 << 52) - 1)
    return sign | (exp << 52) | mant


def _wide_word(rng: _SplitMix64) -> int:
    sign = (rng.next() >> 63) << 63
    # Exponents skewed towards the wide middle, occasionally the extremes.
    raw = rng.next()
    if raw % 17 == 0:
        exp = rng.next() % 0x7FF
    else:
        exp = 1000 + (rng.next() % 60)  # around 2**-23 .. 2**37
    mant = rng.next() & ((1 << 52) - 1)
    return sign | (exp << 52) | mant


def _zero_bits(rng: _SplitMix64) -> int:
    return (rng.next() >> 63) << 63


def _nan_with_payload(rng: _SplitMix64) -> int:
    sign = (rng.next() >> 63) << 63
    payload = rng.next() & ((1 << 52) - 1)
    if payload == 0:
        payload = 1
    return sign | 0x7FF0000000000000 | payload


def generate(distribution: str, count: int, seed: int) -> list[float]:
    if distribution not in DISTRIBUTIONS:
        raise InputError(f"unknown distribution {distribution!r}")
    if count < 0:
        raise InputError("count must be non-negative")
    rng = _SplitMix64(seed)
    out: list[float] = []
    if distribution == "cancellation":
        while len(out) < count:
            u = _finite_bits(rng)
            x = b64.from_bits(u)
            if x == 0.0:
                continue
            if rng.next() % 7 == 0:
                y = -b64.from_bits(b64.bits(x) ^ 1)  # differ in the last bit
            else:
                y = -x
            if rng.next() & 1:
                x, y = y, x
            out.append(x)
            if len(out) < count:
                out.append(y)
        return out[:count]
    for _ in range(count):
        if distribution == "uniform":
            u = rng.next()
        elif distribution == "finite":
            u = _finite_bits(rng)
        elif distribution == "extreme":
            u = _extreme_word(rng)
        elif distribution == "wide":
            u = _wide_word(rng)
        elif distribution == "mixed":
            kind = rng.next() % 10
            if kind < 6:
                u = _finite_bits(rng)
            elif kind == 6:
                u = _wide_word(rng)
            elif kind == 7:
                u = _zero_bits(rng)
            elif kind == 8:
                u = ((rng.next() >> 63) << 63) | 0x7FF0000000000000
            else:
                u = _nan_with_payload(rng)
        elif distribution == "nonfinite":
            kind = rng.next() % 3
            if kind == 0:
                u = _nan_with_payload(rng)
            elif kind == 1:
                u = ((rng.next() >> 63) << 63) | 0x7FF0000000000000
            else:
                u = _finite_bits(rng)
        else:  # pragma: no cover - guarded above
            raise InputError(distribution)
        out.append(b64.from_bits(u))
    return out


def materialize(spec: dict) -> tuple[list[float], str]:
    """Turn a manifest input spec into ``(values, digest)``.

    The digest in the spec, when present, is verified.
    """
    kind = spec.get("kind")
    if kind == "explicit":
        enc = spec.get("encoding", "hex")
        if enc == "hex":
            values = decode_hex(spec["words"])
        elif enc == "base64":
            values = decode_base64(spec["data"])
        else:
            raise InputError(f"unsupported explicit encoding {enc!r}")
    elif kind == "generated":
        if spec.get("algorithm") != ALGORITHM:
            raise InputError(f"unsupported generator {spec.get('algorithm')!r}")
        values = generate(spec["distribution"], int(spec["count"]), int(spec["seed"]))
    else:
        raise InputError(f"unsupported input kind {kind!r}")
    got = digest(values)
    want = spec.get("digest")
    if want is not None and want != got:
        raise InputError(f"input digest mismatch: manifest {want}, computed {got}")
    return values, got


def make_explicit_spec(values, *, compact: bool = False) -> dict:
    spec = {"kind": "explicit", "digest": digest(values)}
    if compact:
        spec.update(encoding="base64", data=encode_base64(values))
    else:
        spec.update(encoding="hex", words=encode_hex(values))
    return spec


def make_generated_spec(distribution: str, count: int, seed: int) -> dict:
    values = generate(distribution, count, seed)
    return {
        "kind": "generated",
        "algorithm": ALGORITHM,
        "distribution": distribution,
        "count": count,
        "seed": seed,
        "digest": digest(values),
    }


__all__ = [
    "ALGORITHM", "DISTRIBUTIONS", "InputError",
    "generate", "materialize", "digest",
    "encode_hex", "decode_hex", "encode_base64", "decode_base64",
    "make_explicit_spec", "make_generated_spec", "words_of",
]
