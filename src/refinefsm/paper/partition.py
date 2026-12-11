"""Algorithm 2: representative-set solving (representative range inference).

Algorithm 1's ``Isolate`` returns a decisive field ``f`` and one concrete
value ``r_i``.  A representative, however, stands for a *set* of field
values that the implementation routes through the same behavior.  This
module infers that set from the probe records:

1. group single-field samples by behavior signature ``(out, err, sigma)``;
2. small domains (1 byte / enum / bitfield, <= ``small_domain`` values) are
   exhausted, yielding an exact set;
3. large ordered domains are assumed piecewise constant; class boundaries
   are located by binary search between adjacent samples with different
   signatures, with structural points (0, 1, min-1, min, max, max+1,
   powers of two, seeded random) bootstrapping the sample set;
4. non-contiguous classes are unions of intervals;
5. cross-field validation downgrades a class to ``sampled_only`` when a
   member's signature is not reproducible;
6. counterexample/AAR refinement splits a class at a witness value (the
   ``split_at`` helper).

The inferred sets are the paper's "representative's represented set"; they
feed compliance checks (a finding's scope is a set, not a single value).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field as dc_field, replace
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Signature",
    "RepresentedSet",
    "PartitionResult",
    "SetSolver",
    "ProbeBudgetExceeded",
]


def _sha_int(*parts: object) -> int:
    h = hashlib.sha256("|".join(repr(p) for p in parts).encode("utf-8"))
    return int.from_bytes(h.digest(), "big")


def _canon(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, bytes):
        return v.hex()
    if isinstance(v, str):
        return v
    return repr(v)


def _normalise_intervals(
        intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge adjacent/overlapping inclusive intervals."""
    out: list[list[int]] = []
    for lo, hi in sorted((int(a), int(b)) for a, b in intervals):
        if lo > hi:
            continue
        if out and lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


@dataclass(frozen=True)
class Signature:
    """Behavior signature of one probe: external output + state snapshot.

    ``out`` and ``err`` are canonicalized to strings; ``sigma`` is the
    projected V_state snapshot (hex string).  ``raw_var`` is optional and
    never part of ``key`` (the projection is what the paper's Eq. 1 uses).
    """

    out: str
    err: str
    sigma: str

    @classmethod
    def from_observation(cls, obs: Mapping) -> "Signature":
        sigma = obs.get("sigma", obs.get("var", obs.get("raw_var", "")))
        return cls(out=_canon(obs.get("out")), err=_canon(obs.get("err")),
                   sigma=_canon(sigma))

    def key(self) -> tuple[str, str, str]:
        return (self.out, self.err, self.sigma)

    def to_dict(self) -> dict:
        return {"out": self.out, "err": self.err, "sigma": self.sigma}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Signature":
        return cls(out=_canon(raw.get("out")), err=_canon(raw.get("err")),
                   sigma=_canon(raw.get("sigma")))


@dataclass(frozen=True)
class RepresentedSet:
    """One behavior-equivalence class of a field domain.

    ``intervals`` are inclusive integer intervals, sorted and disjoint.
    ``representative`` is the concrete field value used as the alphabet
    symbol; ``signature`` is the class's behavior signature.  ``confidence``
    is one of ``exact`` (small-domain exhaustion), ``bounded`` (every
    interval endpoint confirmed by adjacent probes), ``sampled_only`` (no
    boundary claim; only the sampled values are covered) or ``aar_split``
    (split by counterexample evidence, not by the immediate signature).
    """

    field: str
    intervals: Tuple[Tuple[int, int], ...]
    representative: int
    signature: Signature
    confidence: str = "bounded"
    boundary_probes: Tuple[dict, ...] = dc_field(default_factory=tuple)
    interaction: bool = False
    sampled_values: Tuple[int, ...] = dc_field(default_factory=tuple)
    q: str = ""
    alpha: str = ""

    def __post_init__(self) -> None:
        if self.confidence not in ("exact", "bounded", "sampled_only",
                                   "aar_split", "rfc"):
            raise ValueError(f"bad confidence {self.confidence!r}")
        last = None
        for lo, hi in self.intervals:
            if lo > hi:
                raise ValueError(f"bad interval {lo}..{hi}")
            if last is not None and lo <= last:
                raise ValueError("intervals must be sorted and disjoint")
            last = hi

    def contains(self, value: int) -> bool:
        return any(lo <= int(value) <= hi for lo, hi in self.intervals)

    def size(self) -> int:
        return sum(hi - lo + 1 for lo, hi in self.intervals)

    def as_ranges(self) -> list[list[int]]:
        return [list(r) for r in self.intervals]

    def to_dict(self) -> dict:
        return {
            "field": self.field,
            "intervals": self.as_ranges(),
            "representative": self.representative,
            "signature": self.signature.to_dict(),
            "confidence": self.confidence,
            "boundary_probes": list(self.boundary_probes),
            "interaction": self.interaction,
            "sampled_values": list(self.sampled_values),
            "q": self.q,
            "alpha": self.alpha,
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> "RepresentedSet":
        return cls(
            field=str(raw["field"]),
            intervals=tuple((int(a), int(b)) for a, b in raw["intervals"]),
            representative=int(raw["representative"]),
            signature=Signature.from_dict(raw["signature"]),
            confidence=str(raw.get("confidence", "bounded")),
            boundary_probes=tuple(raw.get("boundary_probes") or ()),
            interaction=bool(raw.get("interaction", False)),
            sampled_values=tuple(int(v) for v in
                                 (raw.get("sampled_values") or ())),
            q=str(raw.get("q", "")), alpha=str(raw.get("alpha", "")),
        )


@dataclass(frozen=True)
class PartitionResult:
    field: str
    q: str
    alpha: str
    sets: Tuple[RepresentedSet, ...]
    domain: Tuple[int, int]
    exact: bool
    probes: int
    samples: int
    note: str = ""

    def set_of(self, value: int) -> Optional[RepresentedSet]:
        for rs in self.sets:
            if rs.contains(value):
                return rs
        return None

    def to_dict(self) -> dict:
        return {
            "field": self.field, "q": self.q, "alpha": self.alpha,
            "sets": [s.to_dict() for s in self.sets],
            "domain": list(self.domain), "exact": self.exact,
            "probes": self.probes, "samples": self.samples,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> "PartitionResult":
        return cls(
            field=str(raw["field"]), q=str(raw.get("q", "")),
            alpha=str(raw.get("alpha", "")),
            sets=tuple(RepresentedSet.from_dict(s) for s in raw["sets"]),
            domain=(int(raw["domain"][0]), int(raw["domain"][1])),
            exact=bool(raw["exact"]), probes=int(raw.get("probes", 0)),
            samples=int(raw.get("samples", 0)),
            note=str(raw.get("note", "")),
        )


class ProbeBudgetExceeded(RuntimeError):
    """Raised when the solver needs a probe beyond its declared budget."""


class SetSolver:
    """Infer behavior classes of one field domain from probe samples.

    ``probe(value)`` executes a single-field mutation (other fields at the
    message's baseline) and returns a :class:`Signature`.  The solver
    caches every probe so boundary search never repeats one.
    """

    def __init__(self, field, probe: Callable[[int], Signature],
                 *, max_probes: int = 256, small_domain: int = 256,
                 structure_points: int = 12, random_points: int = 8,
                 seed: str = "refinefsm",
                 interaction_probe: Optional[
                     Callable[[int], Signature]] = None) -> None:
        self.field = field
        self.probe = probe
        self.max_probes = int(max_probes)
        self.small_domain = int(small_domain)
        self.structure_points = int(structure_points)
        self.random_points = int(random_points)
        self.seed = str(seed)
        self.interaction_probe = interaction_probe
        self.cache: dict[int, Signature] = {}
        self.probes = 0
        self._exhausted = False

    # -- probing --------------------------------------------------------
    def _sig(self, value: int, required: bool = True) -> Optional[Signature]:
        v = self.field.clamp(value)
        if v in self.cache:
            return self.cache[v]
        if self.probes >= self.max_probes:
            self._exhausted = True
            if required:
                raise ProbeBudgetExceeded(
                    f"{self.field.name}: probe budget "
                    f"{self.max_probes} exhausted")
            return None
        sig = self.probe(v)
        self.probes += 1
        self.cache[v] = sig
        return sig

    # -- structure points ----------------------------------------------
    def _structure_values(self) -> list[int]:
        lo, hi = self.field.domain_lo, self.field.domain_hi
        vals = [lo, lo + 1, hi - 1, hi, 0, 1, hi // 2, hi - 1 - hi // 2]
        # High-order powers first: they bracket the widest intervals, so a
        # truncated structure budget still covers both halves of the domain.
        for bit in range(hi.bit_length() - 1, -1, -1):
            v = 1 << bit
            if v <= hi:
                vals.extend((v - 1, v, v + 1))
        for i in range(self.random_points):
            vals.append(lo + _sha_int(self.seed, self.field.name, i)
                        % (hi - lo + 1))
        return [self.field.clamp(v) for v in vals]

    def _seed_points(self, samples: Mapping[int, Signature],
                     *, structure: bool = True) -> None:
        for v, sig in samples.items():
            self.cache.setdefault(self.field.clamp(v), sig)
        if structure:
            # Reserve most of the budget for boundary search: structure
            # points only bootstrap the domain, they do not locate a
            # transition exactly.
            budget = min(len(self._structure_values()),
                         max(8, self.max_probes // 4), 32)
            for v in self._structure_values()[:budget]:
                if self.probes >= budget:
                    break
                self._sig(v, required=False)

    # -- public ---------------------------------------------------------
    def solve(self, samples: Optional[Mapping[int, Signature]] = None,
              *, q: str = "", alpha: str = "") -> PartitionResult:
        self.cache = {}
        self.probes = 0
        self._exhausted = False
        samples = dict(samples or {})
        lo, hi = self.field.domain_lo, self.field.domain_hi
        exact_domain = self.field.domain_size <= self.small_domain
        # An exact small-domain solve must spend the whole budget on the
        # domain itself, not on structure points (which the exact scan
        # covers anyway).
        self._seed_points(samples, structure=not exact_domain)

        if exact_domain:
            exact = True
            try:
                for v in range(lo, hi + 1):
                    self._sig(v)
            except ProbeBudgetExceeded:
                exact = False
            if exact:
                sets = self._exact_sets(q, alpha)
                return self._finish(PartitionResult(
                    self.field.name, q, alpha, sets, (lo, hi), True,
                    self.probes, len(self.cache)))

        return self._finish(self._bounded_solve(q, alpha))

    def _finish(self, result: PartitionResult) -> PartitionResult:
        """Cross-field validation (paper assumption 1).

        ``interaction_probe`` must probe the same field value while varying
        another message field (or another context fixed at the same q).  A
        member whose signature differs means the single-key-field premise
        does not hold for that class; the class is downgraded to explicit
        sampled values and flagged, never silently generalised.
        """
        if self.interaction_probe is None:
            return result
        new_sets: list[RepresentedSet] = []
        for rs in result.sets:
            members: list[int] = []
            if rs.contains(rs.representative):
                members.append(rs.representative)
            for v in rs.sampled_values:
                if v != rs.representative and rs.contains(v):
                    members.append(v)
                    break
            bad = False
            for v in members[:2]:
                try:
                    sig = self.interaction_probe(v)
                except Exception:
                    bad = True
                    break
                if sig.key() != rs.signature.key():
                    bad = True
                    break
            if bad:
                new_sets.append(replace(rs, interaction=True,
                                        confidence="sampled_only"))
            else:
                new_sets.append(rs)
        return replace(result, sets=tuple(new_sets))

    # -- exact small domain --------------------------------------------
    def _exact_sets(self, q: str, alpha: str) -> tuple[RepresentedSet, ...]:
        lo, hi = self.field.domain_lo, self.field.domain_hi
        groups: list[tuple[Signature, list[tuple[int, int]]]] = []
        cur_sig = None
        cur_lo = lo
        for v in range(lo, hi + 1):
            sig = self.cache[v]
            if cur_sig is None:
                cur_sig, cur_lo = sig, v
            elif sig.key() != cur_sig.key():
                groups.append((cur_sig, [(cur_lo, v - 1)]))
                cur_sig, cur_lo = sig, v
        if cur_sig is not None:
            groups.append((cur_sig, [(cur_lo, hi)]))
        # Merge non-contiguous intervals with the same signature.
        merged: dict[tuple, list] = {}
        for sig, intervals in groups:
            merged.setdefault(sig.key(), [sig, []])[1].extend(intervals)
        out: list[RepresentedSet] = []
        for key in sorted(merged, key=lambda k: (merged[k][1][0][0], k)):
            sig, intervals = merged[key]
            out.append(self._make_set(sig, intervals, q, alpha, "exact"))
        return tuple(out)

    # -- bounded large domain -------------------------------------------
    def _find_boundaries(self) -> list[tuple[int, dict]]:
        """Binary-search every adjacent cached pair with different sigs.

        Boundary search is prioritised over midpoint sampling: a class
        transition between two samples is the expensive, information-rich
        probe, so it must happen before the budget is spent on coverage.
        """
        boundaries: list[tuple[int, dict]] = []
        values = sorted(self.cache)
        for a, b in zip(values, values[1:]):
            sig_a, sig_b = self.cache[a], self.cache[b]
            if sig_a.key() == sig_b.key():
                continue
            try:
                boundary = self._boundary(a, b, sig_b)
            except ProbeBudgetExceeded:
                boundary = None
            if boundary is None:
                boundaries.append((a + 1, {"left": a, "right": b,
                                           "confirmed": False}))
            else:
                boundaries.append((boundary, {
                    "left": boundary - 1, "right": boundary,
                    "sig_left": self.cache.get(boundary - 1).to_dict()
                    if boundary - 1 in self.cache else None,
                    "sig_right": self.cache.get(boundary).to_dict()
                    if boundary in self.cache else None,
                    "confirmed": True}))
        return boundaries

    def _bounded_solve(self, q: str, alpha: str) -> PartitionResult:
        lo, hi = self.field.domain_lo, self.field.domain_hi
        # 1. Locate every observed class transition by binary search.
        boundaries = self._find_boundaries()
        # 2. Spend remaining budget discovering unseen classes at gap
        #    midpoints, re-running boundary search after each discovery.
        for _ in range(self.structure_points):
            if self.probes >= self.max_probes:
                break
            gaps = self._gaps(lo, hi)
            if not gaps:
                break
            a, b = max(gaps, key=lambda ab: ab[1] - ab[0])
            if b - a <= 1:
                break
            self._sig((a + b) // 2, required=False)
            boundaries = self._find_boundaries()
        boundaries = self._find_boundaries()
        # 3. Build segments from domain start, cached points and boundaries.
        cuts = sorted({lo} | {v for v in self.cache} |
                      {b for b, _ in boundaries} | {hi + 1})
        merged: dict[tuple, list] = {}
        for start, end_excl in zip(cuts, cuts[1:]):
            if start >= end_excl:
                continue
            v = start
            sig = self.cache.get(v)
            if sig is None:
                sig = self._sig(v, required=False)
            if sig is None:
                # No evidence for this segment: attach it to the previous
                # class with sampled_only confidence (disclosed).
                if not merged:
                    continue
                key = next(reversed(merged))
                merged[key][1].append((start, end_excl - 1))
                continue
            merged.setdefault(sig.key(), [sig, []])[1].append(
                (start, end_excl - 1))
        # 4. Confidence: every class endpoint must be a confirmed boundary
        #    or a domain endpoint, and no signature may be missing.
        out: list[RepresentedSet] = []
        any_gap = any(not m.get("confirmed") for _b, m in boundaries)
        for key in sorted(merged, key=lambda k: (merged[k][1][0][0], k)):
            sig, intervals = merged[key]
            conf = "sampled_only" if (any_gap or self._exhausted) \
                else "bounded"
            out.append(self._make_set(sig, intervals, q, alpha, conf,
                                      boundaries=tuple(
                                          meta for _b, meta in boundaries)))
        return PartitionResult(self.field.name, q, alpha, tuple(out),
                               (lo, hi), False, self.probes,
                               len(self.cache),
                               note=("probe budget exceeded; gaps are "
                                     "sampled_only" if self._exhausted
                                     else ""))

    def _gaps(self, lo: int, hi: int) -> list[tuple[int, int]]:
        values = sorted(self.cache)
        gaps = []
        for a, b in zip([lo - 1] + values, values + [hi + 1]):
            if b - a > 1:
                gaps.append((a, b))
        return gaps

    def _boundary(self, a: int, b: int,
                  sig_b: Signature) -> Optional[int]:
        """Smallest x in (a, b] whose signature equals ``sig_b``."""
        lo, hi = a + 1, b
        while lo < hi:
            mid = (lo + hi) // 2
            sig = self._sig(mid)
            if sig.key() == sig_b.key():
                hi = mid
            else:
                lo = mid + 1
        return lo

    # -- set construction ----------------------------------------------
    def _make_set(self, sig: Signature, intervals: Iterable[tuple[int, int]],
                  q: str, alpha: str, confidence: str,
                  boundaries: Sequence[dict] = ()) -> RepresentedSet:
        intervals = _normalise_intervals(intervals)
        # Representative: preferred boundary value inside the class, else
        # the smallest sampled value, else the first interval start.
        inside = [v for v in self.field.preferred_values()
                  if any(lo <= v <= hi for lo, hi in intervals)]
        sampled = sorted(v for v in self.cache
                         if any(lo <= v <= hi for lo, hi in intervals))
        if inside:
            rep = inside[0]
        elif sampled:
            rep = sampled[0]
        else:
            rep = intervals[0][0]
        # Boundary evidence relevant to this class.
        ev = tuple(meta for meta in boundaries
                   if any(lo <= meta.get("right", -1) <= hi
                          or any(lo <= x <= hi for x in
                                 (meta.get("left", -1),
                                  meta.get("right", -1)))
                          for lo, hi in intervals))
        return RepresentedSet(
            field=self.field.name, intervals=tuple(intervals),
            representative=rep, signature=sig, confidence=confidence,
            boundary_probes=ev,
            sampled_values=tuple(sampled), q=q, alpha=alpha)


def split_at(partition: PartitionResult, witness: int,
             *, q: Optional[str] = None) -> PartitionResult:
    """AAR refinement: split the class containing ``witness`` into two.

    The immediate probe signature may be identical (the discriminating
    evidence is a future suffix/observation), so this deliberately splits
    at the witness value and marks both halves ``aar_split``.  The caller
    registers the witness's half as a new representative symbol.
    """
    w = int(witness)
    target = partition.set_of(w)
    if target is None:
        return partition
    left: list[tuple[int, int]] = []
    right: list[tuple[int, int]] = []
    for lo, hi in target.intervals:
        if hi < w:
            left.append((lo, hi))
        elif lo > w:
            right.append((lo, hi))
        else:
            if lo <= w - 1:
                left.append((lo, w - 1))
            right.append((w, hi))
    new_sets: list[RepresentedSet] = []
    left = _normalise_intervals(left)
    right = _normalise_intervals(right)
    for rs in partition.sets:
        if rs is not target:
            new_sets.append(rs)
            continue
        if left:
            left_rep = rs.representative
            if not any(lo <= left_rep <= hi for lo, hi in left):
                left_rep = left[-1][1]
            new_sets.append(RepresentedSet(
                field=rs.field, intervals=tuple(left),
                representative=left_rep, signature=rs.signature,
                confidence="aar_split", boundary_probes=rs.boundary_probes,
                interaction=rs.interaction, sampled_values=rs.sampled_values,
                q=rs.q, alpha=rs.alpha))
        if right:
            new_sets.append(RepresentedSet(
                field=rs.field, intervals=tuple(right),
                representative=w, signature=rs.signature,
                confidence="aar_split", boundary_probes=rs.boundary_probes,
                interaction=rs.interaction, sampled_values=rs.sampled_values,
                q=rs.q, alpha=rs.alpha))
    new_sets.sort(key=lambda s: s.intervals[0][0])
    return PartitionResult(
        field=partition.field, q=partition.q if q is None else q,
        alpha=partition.alpha, sets=tuple(new_sets),
        domain=partition.domain, exact=partition.exact,
        probes=partition.probes, samples=partition.samples,
        note="aar_split")


# ---------------------------------------------------------------------------
# RFC-candidate-driven representative-set solving (the paper's primary path)
# ---------------------------------------------------------------------------

def _legal_intervals(field) -> list[tuple[int, int]]:
    """RFC/field legal domain as inclusive intervals (enum values as points)."""
    legal = [(int(a), int(b)) for a, b in (field.legal or ())]
    if getattr(field, "enum", None):
        legal += [(int(v), int(v)) for _name, v in field.enum]
    return _normalise_intervals(legal)


def _in_legal(value: int, legal) -> bool:
    return any(a <= value <= b for a, b in legal)


def _complement_intervals(legal, lo: int, hi: int) -> list[tuple[int, int]]:
    out, cur = [], lo
    for a, b in legal:
        if a > cur:
            out.append((cur, a - 1))
        cur = max(cur, b + 1)
    if cur <= hi:
        out.append((cur, hi))
    return out


def rfc_candidates(field, *, seed: str = "refinefsm",
                   max_enum: int = 64,
                   random_points: int = 4) -> list[int]:
    """The field's *meaningful* values, per its RFC/field model.

    - enum / legal-domain field: enumerate the legal members (up to
      ``max_enum`` per interval; endpoints otherwise) plus complement
      representatives adjacent to every legal boundary and the domain ends;
    - length/other field: structural/boundary values plus seeded fuzz points.
    This is the candidate list the paper's Algorithm 2 probes; it never
    assumes that every value of a large domain is meaningful.
    """
    lo, hi = field.domain_lo, field.domain_hi
    legal = _legal_intervals(field)
    vals: list[int] = []
    if getattr(field, "synthetic", False):
        # Synthetic op-family index: only the family's own members; there is
        # no wire-domain complement to probe (the adapter wraps values).
        for a, b in legal:
            if b - a + 1 <= max_enum:
                vals.extend(range(a, b + 1))
            else:
                vals.extend((a, b))
        return [field.clamp(v) for v in sorted(set(vals))]
    if legal:
        for a, b in legal:
            if b - a + 1 <= max_enum:
                vals.extend(range(a, b + 1))
            else:
                vals.extend((a, b))
        for a, b in legal:
            vals.extend((a - 1, b + 1))
        vals.extend((lo, lo + 1, hi - 1, hi))
    else:
        vals.extend((lo, lo + 1, hi // 2, hi - 1, hi))
        for bit in range(hi.bit_length() - 1, -1, -1):
            v = 1 << bit
            if v <= hi:
                vals.extend((v - 1, v, v + 1))
        for i in range(random_points):
            vals.append(lo + _sha_int(seed, field.name, i) % (hi - lo + 1))
    return [field.clamp(v) for v in sorted(set(vals))]


def _rfc_representative(field, intervals, legal, cache) -> int:
    """Prefer an illegal boundary witness when the class contains illegal
    values (the paper's enlarged-normal / silent-complement cases); otherwise
    the legal lower bound of the class."""
    inside = [v for v in cache if any(a <= v <= b for a, b in intervals)]
    illegal_inside = [v for v in inside if not _in_legal(v, legal)]
    if illegal_inside:
        for a, b in legal:
            for cand in (a - 1, b + 1):
                if any(x <= cand <= y for x, y in intervals):
                    return field.clamp(cand)
        return min(illegal_inside)
    legal_inside = [v for v in inside if _in_legal(v, legal)]
    if legal_inside:
        # The smallest legal value actually inside THIS class; do not return
        # the legal interval's lower bound when the class is a later legal
        # sub-run (e.g. record_type 21 belongs to [21,21], not [20,24]).
        return min(legal_inside)
    if inside:
        return min(inside)
    return intervals[0][0]


def rfc_solve(field, probe, *, q: str = "", alpha: str = "",
              seed: str = "refinefsm", max_probes: int = 256,
              max_enum: int = 64) -> PartitionResult:
    """Representative-set solving over the RFC/field candidate values.

    For a legal domain (enum or RFC range) each class's set is the RFC
    category: the legal interval(s) whose probed members share the class
    signature, plus the complement interval(s) when the complement
    representatives share it.  If an illegal value behaves like the
    baseline, the class set contains both the legal and complement values
    (the paper's "normal set expanded beyond the RFC" case).  For a
    length/other field the probed boundary values define the intervals.
    """
    lo, hi = field.domain_lo, field.domain_hi
    legal = _legal_intervals(field)
    synthetic = bool(getattr(field, "synthetic", False))
    if synthetic and legal:
        # The synthetic field's domain is exactly its legal index range.
        lo = min(a for a, _b in legal)
        hi = max(b for _a, b in legal)
    candidates = rfc_candidates(field, seed=seed, max_enum=max_enum)
    cache: dict[int, Signature] = {}
    probes = 0
    for v in candidates:
        if probes >= max_probes:
            break
        cache[v] = probe(v)
        probes += 1
    if not cache:
        return PartitionResult(field.name, q, alpha, (), (lo, hi), False,
                               0, 0, note="no rfc candidate probed")

    # Ordered probed values define maximal behavior runs.  A run boundary is
    # either a probed transition or a domain endpoint -- the paper's "fuzz
    # the meaningful values and observe whether behavior changes".
    ordered = sorted(cache)
    runs: list[tuple[int, int, Signature]] = []
    start = prev = ordered[0]
    for v in ordered[1:]:
        if cache[v].key() != cache[prev].key():
            runs.append((start, prev, cache[prev]))
            start = v
        prev = v
    runs.append((start, prev, cache[prev]))

    fully_enumerated = not legal or all(
        b - a + 1 <= max_enum for a, b in legal)
    if legal:
        confidence = ("rfc" if fully_enumerated and probes < max_probes
                      else "sampled_only")
    else:
        confidence = ("bounded" if probes < max_probes
                      else "sampled_only")

    sets: list[RepresentedSet] = []
    for i, (run_lo, _run_hi, sig) in enumerate(runs):
        left = lo if i == 0 else run_lo
        right = runs[i + 1][0] - 1 if i + 1 < len(runs) else hi
        if right < left:
            continue
        rep = _rfc_representative(field, ((left, right),), legal, cache)
        sets.append(RepresentedSet(
            field=field.name, intervals=((left, right),),
            representative=rep, signature=sig, confidence=confidence,
            sampled_values=tuple(ordered), q=q, alpha=alpha))

    # One signature may occur in several disjoint runs; one class carries all
    # its intervals (the representative is chosen on the merged set).
    merged: dict[tuple, list[RepresentedSet]] = {}
    for rs in sets:
        merged.setdefault(rs.signature.key(), []).append(rs)
    out: list[RepresentedSet] = []
    for _key, rs_list in merged.items():
        intervals = [iv for rs in rs_list for iv in rs.intervals]
        norm = _normalise_intervals(intervals)
        first = rs_list[0]
        out.append(RepresentedSet(
            field=field.name, intervals=tuple(norm),
            representative=_rfc_representative(field, norm, legal, cache),
            signature=first.signature, confidence=first.confidence,
            sampled_values=first.sampled_values, q=q, alpha=alpha))
    out.sort(key=lambda s: s.intervals[0][0])
    return PartitionResult(field.name, q, alpha, tuple(out), (lo, hi),
                           fully_enumerated and probes < max_probes,
                           probes, len(cache), note="rfc-candidates")
