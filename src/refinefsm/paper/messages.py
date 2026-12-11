"""Plaintext message/field model and deterministic mutation strategies.

This module is stage §5.2 of paper_zh.tex: the tester mutates *plaintext*
message fields (boundary replacement, enum flip, neighbourhood +/-, random
bytes) while keeping the structural length boundaries intact; the test
mapper then encrypts/MACs the plaintext under the current session keys.

The model is deliberately protocol-agnostic.  A target adapter builds a
:class:`MessageSpec` from the target's wire template and declares the
fields that are safe to mutate.  Random/opaque fields (nonces, keys,
signature bytes) are declared ``mutable=False`` so the paper's assumption 1
("one key field decides the branch") is not violated by meaningless
mutations.

All mutation values are derived from a SHA-256 seed, so a run is
byte-identical across processes and machines (Python's built-in ``hash`` is
salted per process and must never be used here).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field as dc_field
from typing import Iterable, Mapping, Optional, Sequence, Tuple

__all__ = [
    "FieldSpec",
    "MessageSpec",
    "Mutation",
    "Mutator",
]


def _sha_int(*parts: object) -> int:
    h = hashlib.sha256("|".join(repr(p) for p in parts).encode("utf-8"))
    return int.from_bytes(h.digest(), "big")


def _dedup_ints(values: Iterable[int]) -> tuple[int, ...]:
    seen: set[int] = set()
    out: list[int] = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return tuple(out)


@dataclass(frozen=True)
class FieldSpec:
    """One mutable field of a plaintext message.

    ``offset`` is the byte offset inside the plaintext message.  ``width``
    is the physical field width in bytes.  ``kind`` is one of:

    - ``uint``     : unsigned integer (``endian`` controls byte order);
    - ``enum``     : unsigned integer with a closed set of known values;
    - ``bytes``    : opaque fixed-width bytes (mutations use run values);
    - ``bitfield`` : ``bit_offset``/``bit_width`` inside the byte field.

    ``legal`` is the RFC/branch legal domain as inclusive integer ranges.
    It is used by boundary mutation and by Algorithm 2's representative
    choice (legal lower bound - 1 is the paper's preferred representative).
    ``length_of_start``/``length_of_end`` mark a length-prefix field whose
    value must track the byte length of the enclosing structure; the
    ``end`` is ``None`` for "to the end of the message".
    """

    name: str
    offset: int
    width: int
    kind: str = "uint"
    legal: Optional[Tuple[Tuple[int, int], ...]] = None
    enum: Optional[Tuple[Tuple[str, int], ...]] = None
    bit_offset: Optional[int] = None
    bit_width: Optional[int] = None
    length_of_start: Optional[int] = None
    length_of_end: Optional[int] = None
    endian: str = "big"
    mutable: bool = True
    strategy: str = "auto"
    # Synthetic fields are not wire bytes: their value is an index into a
    # target adapter's mutation/op family (e.g. SSH mutant batteries).  The
    # RFC-candidate path must only enumerate the family's own members and
    # never invent complement/domain-end values (they would wrap modulo the
    # family size in the adapter).
    synthetic: bool = False

    def __post_init__(self) -> None:
        if self.offset < 0 or self.width <= 0:
            raise ValueError(f"{self.name}: bad offset/width")
        if self.kind not in ("uint", "enum", "bytes", "bitfield"):
            raise ValueError(f"{self.name}: unknown kind {self.kind!r}")
        if self.kind == "bitfield":
            if self.bit_width is None or self.bit_width <= 0:
                raise ValueError(f"{self.name}: bitfield needs bit_width")
            if self.bit_offset is None or self.bit_offset < 0:
                raise ValueError(f"{self.name}: bitfield needs bit_offset")
            if self.bit_offset + self.bit_width > 8 * self.width:
                raise ValueError(f"{self.name}: bitfield exceeds width")
        if self.endian not in ("big", "little"):
            raise ValueError(f"{self.name}: bad endian {self.endian!r}")
        if self.legal is not None:
            for lo, hi in self.legal:
                if lo > hi:
                    raise ValueError(f"{self.name}: bad legal range {lo}..{hi}")

    # -- domain ---------------------------------------------------------
    @property
    def domain_lo(self) -> int:
        return 0

    @property
    def domain_hi(self) -> int:
        if self.kind == "bitfield":
            return (1 << int(self.bit_width)) - 1
        return (1 << (8 * self.width)) - 1

    @property
    def domain_size(self) -> int:
        return self.domain_hi - self.domain_lo + 1

    def clamp(self, value: int) -> int:
        return max(self.domain_lo, min(self.domain_hi, int(value)))

    # -- read/write -----------------------------------------------------
    def read_bytes(self, buf: bytes) -> bytes:
        end = self.offset + self.width
        if end > len(buf):
            raise ValueError(
                f"{self.name}: field [{self.offset}:{end}] outside "
                f"message of {len(buf)} bytes")
        return bytes(buf[self.offset:end])

    def read_int(self, buf: bytes) -> int:
        raw = self.read_bytes(buf)
        value = int.from_bytes(raw, self.endian)
        if self.kind == "bitfield":
            value = (value >> int(self.bit_offset)) & (
                (1 << int(self.bit_width)) - 1)
        return value

    def encode_int(self, value: int) -> bytes:
        v = int(value)
        if not (self.domain_lo <= v <= self.domain_hi):
            raise ValueError(
                f"{self.name}: value {v} outside domain "
                f"{self.domain_lo}..{self.domain_hi}")
        if self.kind == "bitfield":
            raise ValueError("encode_int cannot encode a bitfield directly")
        return v.to_bytes(self.width, self.endian)

    def write_int(self, buf: bytearray, value: int) -> None:
        v = int(value)
        if not (self.domain_lo <= v <= self.domain_hi):
            raise ValueError(
                f"{self.name}: value {v} outside domain "
                f"{self.domain_lo}..{self.domain_hi}")
        if self.kind == "bitfield":
            cur = int.from_bytes(buf[self.offset:self.offset + self.width],
                                 self.endian)
            mask = ((1 << int(self.bit_width)) - 1) << int(self.bit_offset)
            cur = (cur & ~mask) | ((v << int(self.bit_offset)) & mask)
            buf[self.offset:self.offset + self.width] = cur.to_bytes(
                self.width, self.endian)
        else:
            buf[self.offset:self.offset + self.width] = self.encode_int(v)

    # -- representative preference -------------------------------------
    def preferred_values(self) -> tuple[int, ...]:
        """Paper's boundary representatives: legal lower - 1, upper + 1,
        then the legal bounds themselves (clamped to the physical domain).
        """
        out: list[int] = []
        for lo, hi in (self.legal or ()):
            out.extend((lo - 1, hi + 1, lo, hi))
        out.extend((self.domain_lo, self.domain_hi))
        return _dedup_ints(self.clamp(v) for v in out)

    def legal_values(self) -> tuple[int, ...]:
        out: list[int] = []
        for lo, hi in (self.legal or ()):
            out.extend(range(lo, hi + 1))
        for _name, value in (self.enum or ()):
            out.append(int(value))
        return _dedup_ints(v for v in out
                           if self.domain_lo <= v <= self.domain_hi)

    def is_legal(self, value: int) -> bool:
        if self.legal is None and self.enum is None:
            return True
        return int(value) in set(self.legal_values())

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "offset": self.offset,
            "width": self.width,
            "kind": self.kind,
            "legal": [list(r) for r in (self.legal or ())] or None,
            "enum": [list(e) for e in (self.enum or ())] or None,
            "bit_offset": self.bit_offset,
            "bit_width": self.bit_width,
            "length_of_start": self.length_of_start,
            "length_of_end": self.length_of_end,
            "endian": self.endian,
            "mutable": self.mutable,
            "strategy": self.strategy,
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> "FieldSpec":
        legal = raw.get("legal")
        enum = raw.get("enum")
        return cls(
            name=str(raw["name"]), offset=int(raw["offset"]),
            width=int(raw["width"]), kind=str(raw.get("kind", "uint")),
            legal=(tuple((int(a), int(b)) for a, b in legal)
                   if legal else None),
            enum=(tuple((str(n), int(v)) for n, v in enum)
                  if enum else None),
            bit_offset=(None if raw.get("bit_offset") is None
                        else int(raw["bit_offset"])),
            bit_width=(None if raw.get("bit_width") is None
                       else int(raw["bit_width"])),
            length_of_start=(None if raw.get("length_of_start") is None
                             else int(raw["length_of_start"])),
            length_of_end=(None if raw.get("length_of_end") is None
                           else int(raw["length_of_end"])),
            endian=str(raw.get("endian", "big")),
            mutable=bool(raw.get("mutable", True)),
            strategy=str(raw.get("strategy", "auto")),
        )


@dataclass(frozen=True)
class MessageSpec:
    """A plaintext message template plus its field table."""

    alpha: str
    base: bytes
    fields: Tuple[FieldSpec, ...] = dc_field(default_factory=tuple)

    def __post_init__(self) -> None:
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.alpha}: duplicate field names")
        for spec in self.fields:
            if spec.offset + spec.width > len(self.base):
                raise ValueError(
                    f"{self.alpha}.{spec.name}: outside base message")

    def field(self, name: str) -> FieldSpec:
        for spec in self.fields:
            if spec.name == name:
                return spec
        raise KeyError(f"{self.alpha}: no field {name!r}")

    def mutable_fields(self) -> tuple[FieldSpec, ...]:
        return tuple(f for f in self.fields if f.mutable)

    def read(self, name: str, buf: Optional[bytes] = None) -> bytes:
        return self.field(name).read_bytes(self.base if buf is None else buf)

    def read_int(self, name: str, buf: Optional[bytes] = None) -> int:
        return self.field(name).read_int(self.base if buf is None else buf)

    def with_changes(self, changes: Mapping[str, object]) -> bytes:
        """Apply ``field -> int | bytes`` overrides and rebuild lengths."""
        buf = bytearray(self.base)
        for name, value in changes.items():
            spec = self.field(name)
            if isinstance(value, (bytes, bytearray)):
                raw = bytes(value)
                if spec.kind == "bitfield":
                    if len(raw) != spec.width:
                        raise ValueError(f"{name}: bad bitfield bytes")
                    v = int.from_bytes(raw, spec.endian)
                else:
                    if len(raw) != spec.width:
                        raise ValueError(
                            f"{name}: expected {spec.width} bytes")
                    buf[spec.offset:spec.offset + spec.width] = raw
                    continue
            else:
                v = int(value)
            spec.write_int(buf, v)
        return self.rebuild_lengths(bytes(buf))

    def with_override(self, name: str, value: object) -> bytes:
        return self.with_changes({name: value})

    def rebuild_lengths(self, buf: bytes) -> bytes:
        """Recompute every declared length prefix after a field override.

        Inner (larger start offset) lengths are rebuilt first so an outer
        record length sees the final inner sizes.  A ``length_of_end`` of
        ``None`` means "to the end of the message".
        """
        out = bytearray(buf)
        length_fields = [f for f in self.fields
                         if f.length_of_start is not None]
        for spec in sorted(length_fields,
                           key=lambda f: int(f.length_of_start or 0),
                           reverse=True):
            start = int(spec.length_of_start)
            end = len(out) if spec.length_of_end is None \
                else int(spec.length_of_end)
            value = end - start
            if value < 0:
                raise ValueError(f"{spec.name}: negative resolved length")
            spec.write_int(out, value)
        return bytes(out)

    def field_values(self, buf: Optional[bytes] = None) -> dict[str, bytes]:
        data = self.base if buf is None else buf
        return {f.name: f.read_bytes(data) for f in self.fields}

    def describe(self) -> dict:
        return {"alpha": self.alpha, "length": len(self.base),
                "fields": [f.to_dict() for f in self.fields]}


@dataclass(frozen=True)
class Mutation:
    """One concrete plaintext mutation.

    ``changes`` is the ordered tuple of ``(field, encoded bytes)`` pairs.
    ``op`` is a stable human/artifact label.  ``plaintext`` is the exact
    post-mutation plaintext (lengths already rebuilt).
    """

    op: str
    changes: Tuple[Tuple[str, bytes], ...]
    plaintext: bytes

    def change_map(self) -> dict[str, bytes]:
        return {name: raw for name, raw in self.changes}

    def field_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.changes)

    def to_dict(self) -> dict:
        return {"op": self.op,
                "changes": [{"field": n, "value": raw.hex()}
                            for n, raw in self.changes],
                "plaintext": self.plaintext.hex()}


class Mutator:
    """Deterministic plaintext-field mutation generator (§5.2).

    Strategies per field:

    - ``boundary``  : legal lower - 1, lower, upper, upper + 1, 0, max;
    - ``enum``      : every known enum value plus 0 and max;
    - ``neighbour`` : baseline +/- 1, +/- 2;
    - ``random``    : ``n_random`` SHA-256-seeded values.

    ``multi`` combines deterministic pairs of single-field mutations so the
    Isolate step has real work (a single-field corpus makes isolation
    trivial and would hide the algorithm's complement test).
    """

    def __init__(self, seed: str = "refinefsm", n_random: int = 4,
                 n_multi: int = 4, include_multi: bool = True,
                 include_neighbour: bool = True) -> None:
        if n_random < 0 or n_multi < 0:
            raise ValueError("mutation counts must be non-negative")
        self.seed = str(seed)
        self.n_random = int(n_random)
        self.n_multi = int(n_multi)
        self.include_multi = bool(include_multi)
        self.include_neighbour = bool(include_neighbour)

    # -- single field ---------------------------------------------------
    def _boundary_values(self, spec: FieldSpec, base: int) -> list[int]:
        values: list[int] = []
        if spec.legal is not None:
            for lo, hi in spec.legal:
                values.extend((lo - 1, lo, hi, hi + 1))
        if spec.enum is not None:
            values.extend(v for _n, v in spec.enum)
        values.extend((spec.domain_lo, spec.domain_hi))
        if not values:
            values.extend((base, spec.domain_lo, spec.domain_hi))
        return [spec.clamp(v) for v in values]

    def _neighbour_values(self, spec: FieldSpec, base: int) -> list[int]:
        if not self.include_neighbour:
            return []
        return [spec.clamp(base + d) for d in (-2, -1, 1, 2)]

    def _random_values(self, spec: FieldSpec, alpha: str) -> list[int]:
        out: list[int] = []
        span = spec.domain_size
        for i in range(self.n_random):
            out.append(spec.domain_lo
                       + _sha_int(self.seed, alpha, spec.name, i) % span)
        return out

    def _bytes_mutations(self, spec: FieldSpec, base: bytes,
                         alpha: str) -> list[Mutation]:
        out: list[Mutation] = []
        zero = bytes(spec.width)
        full = b"\xff" * spec.width
        for op, raw in (("bytes=00", zero), ("bytes=ff", full)):
            if raw != base:
                out.append(self._one(alpha, spec, raw, op))
        for i in range(self.n_random):
            raw = bytes(
                _sha_int(self.seed, alpha, spec.name, "bytes", i) >> (8 * j)
                & 0xFF for j in range(spec.width))
            out.append(self._one(alpha, spec, raw, f"bytes=random{i}"))
        return out

    def _one(self, alpha: str, spec: FieldSpec, value: object,
             op: str) -> Mutation:
        # The caller supplies a MessageSpec to rebuild lengths; _one only
        # encodes the raw change.  Plaintext is filled by generate().
        if isinstance(value, (bytes, bytearray)):
            raw = bytes(value)
        elif spec.kind == "bitfield":
            # ``changes`` carries the field VALUE (not the shifted byte);
            # MessageSpec.with_changes performs the read-modify-write.
            raw = int(value).to_bytes(spec.width, spec.endian)
        else:
            raw = spec.encode_int(int(value))
        return Mutation(op=f"{spec.name}:{op}",
                        changes=((spec.name, bytes(raw)),),
                        plaintext=b"")

    # -- public ---------------------------------------------------------
    def generate(self, model: MessageSpec,
                 baseline: Optional[bytes] = None) -> list[Mutation]:
        base = model.base if baseline is None else baseline
        singles: list[Mutation] = []
        per_field: dict[str, list[Mutation]] = {}
        for spec in model.mutable_fields():
            if spec.kind == "bytes":
                field_muts = self._bytes_mutations(spec, spec.read_bytes(base),
                                                   model.alpha)
            else:
                cur = spec.read_int(base)
                ints = self._boundary_values(spec, cur)
                ints += self._neighbour_values(spec, cur)
                ints += self._random_values(spec, model.alpha)
                field_muts = []
                seen = set()
                for v in ints:
                    if v == cur or v in seen:
                        continue
                    seen.add(v)
                    field_muts.append(self._one(
                        model.alpha, spec, v, f"={v}"))
            per_field[spec.name] = field_muts
            singles.extend(field_muts)

        # Realise plaintexts, dedup by content, keep deterministic order.
        realised: list[Mutation] = []
        seen_plain: set[bytes] = set()
        for mut in singles:
            plain = model.with_changes(mut.change_map())
            if plain in seen_plain:
                continue
            seen_plain.add(plain)
            realised.append(Mutation(mut.op, mut.changes, plain))

        if not self.include_multi or self.n_multi == 0:
            return realised

        live = {name for mut in realised for name, _raw in mut.changes}
        names = [n for n in per_field if per_field[n] and n in live]
        pairs: list[tuple[str, str]] = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pairs.append((a, b))
        multi: list[Mutation] = []
        for idx in range(min(self.n_multi, len(pairs))):
            a, b = pairs[idx]
            ma = per_field[a][_sha_int(self.seed, model.alpha, a, b, 0)
                              % len(per_field[a])]
            mb = per_field[b][_sha_int(self.seed, model.alpha, b, a, 1)
                              % len(per_field[b])]
            changes = ma.changes + mb.changes
            plain = model.with_changes(dict(changes))
            if plain in seen_plain:
                continue
            seen_plain.add(plain)
            multi.append(Mutation(f"multi:{a}+{b}", changes, plain))
        return realised + multi
