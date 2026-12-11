"""Algorithm 1: alphabet-representative construction (plaintext fuzzing).

For every standard-handshake state ``q`` and every initial symbol ``alpha``:

- ``Baseline(q, alpha)`` builds the message template;
- ``Fuzz(m0)`` produces length-preserving plaintext field mutations;
- ``Probe(q, m')`` restores the session, encrypts/MACs under the live keys,
  sends the message and records ``(o_m, sigma_m)`` in the probe record set
  ``B``;
- if ``sigma_m != sigma_pre``, ``Isolate`` restores each modified field to
  its baseline one at a time and replays, finding the decisive field/value;
- **Algorithm 2** (``partition.SetSolver``) then solves the behavior-class
  of that value over the field domain, and one representative symbol
  ``alpha[r_i]`` is registered per class (dedup key
  ``(field, class_signature)``, not per sampled value).

The paper's literal Algorithm 1 dedups by ``(f, r_i, o_m, sigma_m)``; that
would admit a new symbol for every sampled value with the same behavior.
The representative-set solving step is the correction that makes the
algorithm consistent with §5.2's "one representative per branch" premise and
with RQ2's small alphabet sizes.  The deviation is disclosed in artifacts
and in the paper's method section.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence, Tuple

from .adapters import IsolateResult, ProbeObservation
from .messages import FieldSpec, MessageSpec, Mutation, Mutator
from .partition import (PartitionResult, RepresentedSet, SetSolver,
                        Signature, rfc_solve)

__all__ = [
    "BRecord",
    "BRecordSet",
    "RepresentativeSymbol",
    "AlphabetResult",
    "AlphabetBuilder",
]


def _field_value(spec: FieldSpec, raw: bytes) -> Optional[int]:
    """Decode a mutation's change bytes into the field's integer value."""
    if spec.kind == "bytes":
        return None
    try:
        return int.from_bytes(raw, spec.endian)
    except (TypeError, ValueError):
        return None


def _encode_value(spec: FieldSpec, value: int) -> bytes:
    return int(value).to_bytes(spec.width, spec.endian)


@dataclass(frozen=True)
class BRecord:
    """One probe record in the paper's record set ``B``."""

    schema: str
    target: str
    cell: str
    q: str
    q_access: Tuple[str, ...]
    alpha: str
    m0_hex: str
    m_prime_hex: str
    changes: Tuple[dict, ...]
    sigma_pre: str
    out: str
    err: object
    sigma_m: str
    probe_kind: str = "fuzz"
    decisive_field: Optional[str] = None
    decisive_value: Optional[int] = None
    symbol: Optional[str] = None
    admitted: bool = False
    restore_mode: str = "replay"
    run_ids: Tuple[int, ...] = field(default_factory=tuple)
    represented_set: Optional[dict] = None
    note: str = ""

    def key(self) -> tuple:
        return (self.q, self.alpha, self.m_prime_hex, self.sigma_m,
                self.out, repr(self.err))

    def to_dict(self) -> dict:
        return {
            "schema": self.schema, "target": self.target, "cell": self.cell,
            "q": self.q, "q_access": list(self.q_access),
            "alpha": self.alpha, "m0": self.m0_hex,
            "m_prime": self.m_prime_hex,
            "changes": list(self.changes),
            "sigma_pre": self.sigma_pre, "out": self.out,
            "err": self.err, "sigma_m": self.sigma_m,
            "probe_kind": self.probe_kind,
            "decisive_field": self.decisive_field,
            "decisive_value": self.decisive_value,
            "symbol": self.symbol, "admitted": self.admitted,
            "restore_mode": self.restore_mode,
            "run_ids": list(self.run_ids),
            "represented_set": self.represented_set,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> "BRecord":
        return cls(
            schema=str(raw.get("schema", "refinefsm.paper.B/v1")),
            target=str(raw["target"]), cell=str(raw.get("cell", "")),
            q=str(raw["q"]),
            q_access=tuple(raw.get("q_access") or ()),
            alpha=str(raw["alpha"]), m0_hex=str(raw["m0"]),
            m_prime_hex=str(raw["m_prime"]),
            changes=tuple(raw.get("changes") or ()),
            sigma_pre=str(raw.get("sigma_pre", "")),
            out=str(raw.get("out", "")), err=raw.get("err"),
            sigma_m=str(raw.get("sigma_m", "")),
            probe_kind=str(raw.get("probe_kind", "fuzz")),
            decisive_field=raw.get("decisive_field"),
            decisive_value=(None if raw.get("decisive_value") is None
                            else int(raw["decisive_value"])),
            symbol=raw.get("symbol"),
            admitted=bool(raw.get("admitted", False)),
            restore_mode=str(raw.get("restore_mode", "replay")),
            run_ids=tuple(int(x) for x in (raw.get("run_ids") or ())),
            represented_set=raw.get("represented_set"),
            note=str(raw.get("note", "")),
        )


class BRecordSet:
    """Append-only, duplicate-free probe record set B."""

    def __init__(self, records: Optional[Iterable[BRecord]] = None) -> None:
        self.records: list[BRecord] = []
        self._index: set[tuple] = set()
        for rec in records or ():
            self.append(rec)

    def append(self, rec: BRecord) -> bool:
        key = rec.key()
        if key in self._index:
            return False
        self._index.add(key)
        self.records.append(rec)
        return True

    def extend(self, records: Iterable[BRecord]) -> int:
        return sum(1 for rec in records if self.append(rec))

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def for_cell(self, q: str, alpha: str) -> list[BRecord]:
        return [r for r in self.records
                if r.q == q and r.alpha == alpha]

    def write_jsonl(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for rec in self.records:
                fh.write(json.dumps(rec.to_dict(), sort_keys=True,
                                    ensure_ascii=False) + "\n")

    @classmethod
    def load_jsonl(cls, path: str) -> "BRecordSet":
        out = cls()
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(BRecord.from_dict(json.loads(line)))
        return out


@dataclass(frozen=True)
class RepresentativeSymbol:
    """One ``alpha[r_i]`` alphabet symbol and its represented set(s).

    ``q_sets`` is a tuple of ``(q, RepresentedSet)`` pairs: the partition is
    state-local (Algorithm 2 runs per q), while the symbol itself is a global
    message shape.  ``representative`` is the concrete field value used when
    the learner dispatches the symbol.
    """

    name: str
    alpha: str
    field: str
    representative: int
    q_sets: Tuple[Tuple[str, RepresentedSet], ...] = field(
        default_factory=tuple)
    extra_overrides: Tuple[Tuple[str, int], ...] = field(
        default_factory=tuple)

    def set_for(self, q: str) -> Optional[RepresentedSet]:
        for qq, rs in self.q_sets:
            if qq == q:
                return rs
        return None

    def all_overrides(self) -> Tuple[Tuple[str, int], ...]:
        return ((self.field, self.representative),) + self.extra_overrides

    def to_dict(self) -> dict:
        out = {"name": self.name, "alpha": self.alpha,
               "field": self.field,
               "representative": self.representative,
               "q_sets": [[q, rs.to_dict()] for q, rs in self.q_sets]}
        if self.extra_overrides:
            out["extra_overrides"] = [
                [f, int(v)] for f, v in self.extra_overrides]
        return out

    @classmethod
    def from_dict(cls, raw: Mapping) -> "RepresentativeSymbol":
        return cls(
            name=str(raw["name"]), alpha=str(raw["alpha"]),
            field=str(raw["field"]),
            representative=int(raw["representative"]),
            q_sets=tuple((str(q), RepresentedSet.from_dict(rs))
                         for q, rs in raw.get("q_sets", ())),
            extra_overrides=tuple(
                (str(f), int(v))
                for f, v in raw.get("extra_overrides", ())))


@dataclass(frozen=True)
class AlphabetResult:
    symbols: Tuple[RepresentativeSymbol, ...]
    b_records: BRecordSet
    partitions: Tuple[PartitionResult, ...]
    sigma0: Tuple[str, ...]
    q0: dict
    probes: int
    probes_by_cell: dict
    restore_modes: dict
    notes: Tuple[str, ...] = field(default_factory=tuple)
    isolation_stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = {
            "symbols": [s.to_dict() for s in self.symbols],
            "partitions": [p.to_dict() for p in self.partitions],
            "sigma0": list(self.sigma0), "q0": self.q0,
            "probes": self.probes,
            "probes_by_cell": self.probes_by_cell,
            "restore_modes": self.restore_modes,
            "b_records": len(self.b_records),
            "notes": list(self.notes),
        }
        if self.isolation_stats:
            out["isolation_stats"] = dict(self.isolation_stats)
        return out


class AlphabetBuilder:
    """Algorithm 1 + Algorithm 2 over a :class:`PaperTarget`."""

    def __init__(self, adapter, *, max_symbols: int = 48,
                 partition_max_probes: int = 256,
                 max_probes_per_cell: int = 50000,
                 seed: str = "refinefsm",
                 n_random: int = 4, n_multi: int = 4,
                 record_partition_probes: bool = True,
                 solve_all_fields: bool = False,
                 compliance_fields: Iterable = (),
                 enable_pairwise: bool = True,
                 pair_budget: int = 32) -> None:
        self.adapter = adapter
        self.max_symbols = int(max_symbols)
        self.partition_max_probes = int(partition_max_probes)
        self.max_probes_per_cell = int(max_probes_per_cell)
        self.seed = str(seed)
        self.n_random = int(n_random)
        self.n_multi = int(n_multi)
        self.record_partition_probes = bool(record_partition_probes)
        self.solve_all_fields = bool(solve_all_fields)
        self.compliance_fields = {tuple(x) for x in compliance_fields}
        self.enable_pairwise = bool(enable_pairwise)
        self.pair_budget = max(0, int(pair_budget))
        self.b = BRecordSet()
        self.symbols: list[RepresentativeSymbol] = []
        self.partitions: list[PartitionResult] = []
        self.probes = 0
        self.probes_by_cell: dict[str, int] = {}
        self.notes: list[str] = []
        self.isolation_stats: dict[str, int] = {
            "single_succeeded": 0,
            "pairwise_attempted": 0,
            "pairwise_succeeded": 0,
            "pairwise_probes": 0,
            "unisolated": 0,
        }
        self._symbol_index: dict[tuple, RepresentativeSymbol] = {}
        self._sigma_pre: dict[str, str] = {}
        self._partition_cache: dict[tuple, PartitionResult] = {}
        self._cell_models: dict[tuple, tuple] = {}

    # -- public ---------------------------------------------------------
    def run(self, q0: Optional[Mapping] = None,
            sigma0: Optional[Sequence[str]] = None) -> AlphabetResult:
        q0 = dict(q0 if q0 is not None else self.adapter.q0_accesses())
        sigma0 = list(sigma0 if sigma0 is not None
                      else self.adapter.sigma0())
        restore_modes = {}
        for q in sorted(q0):
            restore_modes[q] = self.adapter.restore_mode()
            self._run_state(q, tuple(q0[q]), sigma0)
        if self.solve_all_fields or self.compliance_fields:
            self._solve_compliance_partitions()
        return AlphabetResult(
            symbols=tuple(self.symbols), b_records=self.b,
            partitions=tuple(self._partition_cache[k]
                             for k in sorted(self._partition_cache,
                                             key=str)),
            sigma0=tuple(sigma0),
            q0={q: list(a) for q, a in q0.items()},
            probes=self.probes, probes_by_cell=dict(self.probes_by_cell),
            restore_modes=restore_modes, notes=tuple(self.notes),
            isolation_stats=dict(self.isolation_stats))

    # -- one state ------------------------------------------------------
    def _run_state(self, q: str, access: Tuple[str, ...],
                   sigma0: Sequence[str]) -> None:
        sigma_pre = self.adapter.sigma_pre(q)
        self._sigma_pre[q] = sigma_pre
        seen_classes: set[tuple] = set()
        for alpha in sigma0:
            model = self.adapter.message_model(alpha)
            m0 = self.adapter.baseline(q, alpha)
            if m0 != model.base:
                model = MessageSpec(alpha, m0, model.fields)
            self._cell_models[(q, alpha)] = (model, m0, access)
            cell = f"{q}/{alpha}"
            if self.probes_by_cell.get(cell, 0) >= self.max_probes_per_cell:
                self.notes.append(f"{cell}: probe cell budget exhausted")
                continue
            mutator = Mutator(seed=f"{self.seed}|{self.adapter.name}|{q}|"
                                   f"{alpha}", n_random=self.n_random,
                              n_multi=self.n_multi)
            fuzz_hook = getattr(self.adapter, "fuzz", None)
            mutations = (list(fuzz_hook(q, alpha))
                         if callable(fuzz_hook)
                         else mutator.generate(model, m0))
            for mutation in mutations:
                if self.probes_by_cell.get(cell, 0) >= \
                        self.max_probes_per_cell:
                    self.notes.append(
                        f"{cell}: probe cell budget exhausted")
                    break
                obs = self._probe(q, access, alpha, m0, mutation,
                                  "fuzz")
                if obs.sigma == sigma_pre:
                    continue
                isolate_hook = getattr(self.adapter, "isolate", None)
                if callable(isolate_hook):
                    iso = isolate_hook(q, alpha, mutation, sigma_pre,
                                       obs.sigma)
                else:
                    iso = self._isolate(q, access, alpha, model, m0,
                                        mutation, sigma_pre)
                if iso is None:
                    self.notes.append(
                        f"{cell}: multi-field mutant could not be isolated")
                    continue
                self._admit(q, access, alpha, model, m0, iso,
                            seen_classes, sigma_pre)

    # -- compliance partitions (fields that never change sigma) ---------
    def _solve_compliance_partitions(self) -> None:
        """Solve sets for single-field probe groups that Algorithm 1 never
        admitted (e.g. an unknown record type that is silently ignored).

        RQ3's silent-handling findings live in these groups: the field never
        changes sigma, so no symbol is admitted, yet compliance needs the
        represented set to scope the finding.
        """
        groups: dict[tuple, set] = {}
        for rec in self.b.records:
            if len(rec.changes) != 1:
                continue
            field = rec.changes[0].get("field")
            if not field:
                continue
            groups.setdefault((rec.q, rec.alpha, field), set()).add(
                (rec.out, repr(rec.err), rec.sigma_m))
        for q, alpha, field in sorted(groups):
            key = (q, alpha, field)
            if key in self._partition_cache:
                continue
            if not self.solve_all_fields and \
                    (alpha, field) not in self.compliance_fields:
                continue
            cell_model = self._cell_models.get((q, alpha))
            if cell_model is None:
                continue
            model, m0, access = cell_model
            spec = model.field(field)
            if spec.kind == "bytes":
                continue
            samples = self._samples_for(q, alpha, field, spec)
            self._partition_cache[key] = self._solve_partition(
                q, access, alpha, model, m0, field, spec, samples)

    # -- probe + record -------------------------------------------------
    def _probe(self, q: str, access: Tuple[str, ...], alpha: str,
               m0: bytes, mutation: Mutation,
               kind: str, **extra) -> ProbeObservation:
        cell = f"{q}/{alpha}"
        obs = self.adapter.probe(q, mutation)
        self.probes += 1
        self.probes_by_cell[cell] = self.probes_by_cell.get(cell, 0) + 1
        rec = BRecord(
            schema="refinefsm.paper.B/v1",
            target=getattr(self.adapter, "name", "unknown"),
            cell=getattr(self.adapter, "cell", ""),
            q=q, q_access=access, alpha=alpha,
            m0_hex=m0.hex(), m_prime_hex=mutation.plaintext.hex(),
            changes=tuple({"field": n, "value": raw.hex()}
                          for n, raw in mutation.changes),
            sigma_pre=self._sigma_pre.get(
                q, self.adapter.sigma_pre(q)),
            out=str(obs.out), err=obs.err, sigma_m=str(obs.sigma),
            probe_kind=kind, restore_mode=obs.restore_mode,
            run_ids=(obs.run_id,) if obs.run_id is not None else (),
            **extra)
        self.b.append(rec)
        return obs

    # -- Isolate (paper line 231 complement form + budgeted pairwise) ---
    def _isolate(self, q: str, access: Tuple[str, ...], alpha: str,
                 model: MessageSpec, m0: bytes, mutation: Mutation,
                 sigma_pre: str) -> Optional[IsolateResult]:
        if not mutation.changes:
            return None
        trials: list[dict] = []
        decisive: list[tuple[str, int]] = []
        numeric_fields: list[tuple[str, FieldSpec, int, int, bytes]] = []
        for field_name, raw in mutation.changes:
            spec = model.field(field_name)
            mutated_value = _field_value(spec, raw)
            if spec.kind == "bytes" or mutated_value is None:
                # Byte/opaque field: the single-key-field premise does not
                # apply; record the trial and continue.
                trials.append({"field": field_name, "decisive": False,
                               "reason": "opaque_field"})
                continue
            base_value = spec.read_int(m0)
            base_raw = spec.read_bytes(m0)
            numeric_fields.append((field_name, spec, mutated_value,
                                   base_value, base_raw))
            restored = dict(mutation.change_map())
            restored[field_name] = (
                _encode_value(spec, base_value)
                if spec.kind == "bitfield" else base_raw)
            plain = model.with_changes(restored)
            restore_mut = Mutation(
                op=f"isolate:{field_name}",
                changes=tuple(restored.items()), plaintext=plain)
            obs = self._probe(q, access, alpha, m0, restore_mut,
                              "isolate")
            reverted = obs.sigma == sigma_pre
            trials.append({
                "field": field_name, "baseline": base_value,
                "mutated": mutated_value, "sigma": obs.sigma,
                "decisive": reverted})
            if reverted:
                decisive.append((field_name, mutated_value))
        if decisive:
            self.isolation_stats["single_succeeded"] += 1
            # Deterministic choice; contested fields are disclosed.
            field_name, value = decisive[0]
            spec = model.field(field_name)
            base = spec.read_int(m0)
            return IsolateResult(field=field_name, value=int(value),
                                 baseline_value=int(base),
                                 trials=tuple(trials),
                                 contested=tuple(f for f, _ in decisive[1:]),
                                 isolation_mode="single")

        # Budgeted pairwise fallback for 2-field joint guards (e.g., disjunctive
        # guards or paired field mutations where reverting either field alone
        # leaves sigma != sigma_pre, while reverting both restores sigma_pre).
        if (self.enable_pairwise and self.pair_budget > 0
                and len(numeric_fields) >= 2):
            self.isolation_stats["pairwise_attempted"] += 1
            pair_probes = 0
            decisive_pairs: list[tuple[tuple[str, int, int],
                                       tuple[str, int, int]]] = []
            for i in range(len(numeric_fields)):
                if pair_probes >= self.pair_budget:
                    break
                f1, s1, v1, b1, br1 = numeric_fields[i]
                for j in range(i + 1, len(numeric_fields)):
                    if pair_probes >= self.pair_budget:
                        break
                    f2, s2, v2, b2, br2 = numeric_fields[j]
                    restored = dict(mutation.change_map())
                    restored[f1] = (_encode_value(s1, b1)
                                    if s1.kind == "bitfield" else br1)
                    restored[f2] = (_encode_value(s2, b2)
                                    if s2.kind == "bitfield" else br2)
                    plain = model.with_changes(restored)
                    restore_mut = Mutation(
                        op=f"isolate_pair:{f1}+{f2}",
                        changes=tuple(restored.items()), plaintext=plain)
                    obs = self._probe(q, access, alpha, m0, restore_mut,
                                      "isolate_pair")
                    pair_probes += 1
                    self.isolation_stats["pairwise_probes"] += 1
                    reverted = obs.sigma == sigma_pre
                    trials.append({
                        "fields": [f1, f2],
                        "baselines": [b1, b2],
                        "mutated": [v1, v2],
                        "sigma": obs.sigma,
                        "decisive": reverted,
                    })
                    if reverted:
                        decisive_pairs.append(((f1, v1, b1), (f2, v2, b2)))
            if decisive_pairs:
                self.isolation_stats["pairwise_succeeded"] += 1
                (f1, v1, b1), (f2, v2, b2) = decisive_pairs[0]
                contested = tuple(
                    f"{p[0][0]}+{p[1][0]}" for p in decisive_pairs[1:])
                return IsolateResult(
                    field=f1, value=int(v1), baseline_value=int(b1),
                    secondary_field=f2, secondary_value=int(v2),
                    secondary_baseline=int(b2),
                    isolation_mode="pairwise",
                    trials=tuple(trials), contested=contested)

        self.isolation_stats["unisolated"] += 1
        return None

    # -- representative-set solving -------------------------------------
    def _solve_partition(self, q: str, access: Tuple[str, ...],
                         alpha: str, model: MessageSpec, m0: bytes,
                         field: str, spec, samples) -> PartitionResult:
        """RFC-candidate path for legal/enum fields; geometric solver only
        for fields whose RFC/field model does not define a domain."""
        probe = lambda v: self._partition_probe(
            q, access, alpha, model, m0, field, spec, v)
        if spec.legal or spec.enum:
            return rfc_solve(
                spec, probe, q=q, alpha=alpha,
                seed=f"{self.seed}|{q}|{alpha}|{field}",
                max_probes=self.partition_max_probes)
        solver = SetSolver(
            spec, probe, max_probes=self.partition_max_probes,
            seed=f"{self.seed}|{q}|{alpha}|{field}")
        return solver.solve(samples, q=q, alpha=alpha)

    # -- admit representative set (Algorithm 2 + symbol) ----------------
    def _admit(self, q: str, access: Tuple[str, ...], alpha: str,
               model: MessageSpec, m0: bytes, iso: IsolateResult,
               seen_classes: set, sigma_pre: str) -> None:
        spec = model.field(iso.field)
        if spec.kind == "bytes":
            self.notes.append(
                f"{q}/{alpha}: decisive field {iso.field} is opaque; "
                "no representable set")
            return
        if iso.is_pairwise and iso.secondary_field is not None \
                and iso.secondary_value is not None:
            # Pairwise representative symbol: bind both decisive fields
            # directly and deduplicate by (q, alpha, f1, f2, sigma_out).
            spec2 = model.field(iso.secondary_field)
            raw1 = _encode_value(spec, spec.clamp(iso.value))
            raw2 = _encode_value(spec2, spec2.clamp(iso.secondary_value))
            plain = model.with_changes({
                iso.field: raw1, iso.secondary_field: raw2})
            pair_mut = Mutation(
                op=f"pair_rep:{iso.field}+{iso.secondary_field}",
                changes=((iso.field, raw1), (iso.secondary_field, raw2)),
                plaintext=plain)
            obs = self._probe(q, access, alpha, m0, pair_mut, "pair_rep")
            sig = obs.signature()
            key = (q, alpha, iso.field, iso.secondary_field, sig.key())
            if key in seen_classes:
                return
            seen_classes.add(key)
            if len(self.symbols) >= self.max_symbols:
                self.notes.append(
                    f"{q}/{alpha}/{iso.field}+{iso.secondary_field}: "
                    f"symbol cap {self.max_symbols} reached; class deferred")
                return
            gkey = (alpha, iso.field, iso.value,
                    iso.secondary_field, iso.secondary_value)
            if gkey in self._symbol_index:
                return
            rs = RepresentedSet(
                field=f"{iso.field}+{iso.secondary_field}",
                intervals=((iso.value, iso.value),),
                representative=iso.value,
                signature=sig,
                confidence="sampled_only",
                interaction=True,
                sampled_values=(iso.value,),
                q=q,
                alpha=alpha,
            )
            name = (f"r{len(self.symbols):03d}_{alpha}_{iso.field}_"
                    f"{iso.value:0{spec.width * 2}x}_{iso.secondary_field}_"
                    f"{iso.secondary_value:0{spec2.width * 2}x}")
            symbol = RepresentativeSymbol(
                name=name, alpha=alpha, field=iso.field,
                representative=iso.value, q_sets=((q, rs),),
                extra_overrides=((iso.secondary_field, iso.secondary_value),))
            self.symbols.append(symbol)
            self._symbol_index[gkey] = symbol
            self.adapter.register_representative(symbol)
            return
        cache_key = (q, alpha, iso.field)
        result = self._partition_cache.get(cache_key)
        if result is None or result.set_of(iso.value) is None:
            samples = self._samples_for(q, alpha, iso.field, spec)
            result = self._solve_partition(
                q, access, alpha, model, m0, iso.field, spec, samples)
            self._partition_cache[cache_key] = result
        rs = result.set_of(iso.value)
        if rs is None:
            self.notes.append(
                f"{q}/{alpha}/{iso.field}: decisive value {iso.value} "
                "has no solved set")
            return
        key = (q, alpha, iso.field, rs.signature.key())
        if key in seen_classes:
            return
        seen_classes.add(key)
        if len(self.symbols) >= self.max_symbols:
            self.notes.append(
                f"{q}/{alpha}/{iso.field}: symbol cap {self.max_symbols} "
                "reached; class deferred")
            return
        # Global symbol dedup by (alpha, field, representative); the same
        # shape at another q contributes its state-local set.
        gkey = (alpha, iso.field, rs.representative)
        existing = self._symbol_index.get(gkey)
        if existing is not None:
            merged = dict(existing.q_sets)
            merged.setdefault(q, rs)
            updated = RepresentativeSymbol(
                name=existing.name, alpha=existing.alpha,
                field=existing.field,
                representative=existing.representative,
                q_sets=tuple(sorted(merged.items())))
            self._replace_symbol(existing, updated)
            self._symbol_index[gkey] = updated
            self.adapter.register_representative(updated)
            return
        name = (f"r{len(self.symbols):03d}_{alpha}_{iso.field}_"
                f"{rs.representative:0{spec.width * 2}x}")
        symbol = RepresentativeSymbol(
            name=name, alpha=alpha, field=iso.field,
            representative=rs.representative, q_sets=((q, rs),))
        self.symbols.append(symbol)
        self._symbol_index[gkey] = symbol
        self.adapter.register_representative(symbol)
        # Mark the B record that admitted this class.
        for rec in reversed(self.b.records):
            if (rec.q == q and rec.alpha == alpha
                    and rec.probe_kind == "fuzz"
                    and rec.decisive_field is None):
                marked = BRecord(**{**rec.__dict__,
                                    "decisive_field": iso.field,
                                    "decisive_value": iso.value,
                                    "symbol": name, "admitted": True,
                                    "represented_set": rs.to_dict()})
                self._replace_b(rec, marked)
                break

    def _replace_symbol(self, old: RepresentativeSymbol,
                        new: RepresentativeSymbol) -> None:
        for i, sym in enumerate(self.symbols):
            if sym is old:
                self.symbols[i] = new
                return

    def _replace_b(self, old: BRecord, new: BRecord) -> None:
        for i, rec in enumerate(self.b.records):
            if rec is old:
                self.b.records[i] = new
                self.b._index.discard(old.key())
                self.b._index.add(new.key())
                return

    # -- partition probe + samples --------------------------------------
    def _partition_probe(self, q: str, access: Tuple[str, ...], alpha: str,
                         model: MessageSpec, m0: bytes, field_name: str,
                         spec: FieldSpec, value: int) -> Signature:
        hook = getattr(self.adapter, "partition_mutation", None)
        if callable(hook):
            mutation = hook(q, alpha, field_name, value)
        else:
            raw = _encode_value(spec, spec.clamp(value))
            plain = model.with_changes({field_name: raw})
            mutation = Mutation(
                op=f"partition:{field_name}",
                changes=((field_name, raw),), plaintext=plain)
        if not self.record_partition_probes:
            obs = self.adapter.probe(q, mutation)
            self.probes += 1
            self.probes_by_cell[f"{q}/{alpha}"] = \
                self.probes_by_cell.get(f"{q}/{alpha}", 0) + 1
            return obs.signature()
        obs = self._probe(q, access, alpha, m0, mutation, "partition")
        return obs.signature()

    def _samples_for(self, q: str, alpha: str, field_name: str,
                     spec: FieldSpec) -> dict[int, Signature]:
        out: dict[int, Signature] = {}
        for rec in self.b.records:
            if rec.q != q or rec.alpha != alpha:
                continue
            if len(rec.changes) != 1:
                continue
            change = rec.changes[0]
            if change.get("field") != field_name:
                continue
            raw = bytes.fromhex(change["value"])
            value = _field_value(spec, raw)
            if value is None:
                continue
            out[value] = Signature(out=rec.out,
                                   err=repr(rec.err)
                                   if rec.err is not None else "",
                                   sigma=rec.sigma_m)
        return out
