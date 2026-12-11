"""Dropbear 2024.86 SSH PaperTarget adapter.

The SSH profile already has an executed 18-symbol alphabet and a live
`StageSSHWireTeacher` mutant battery (`mutants(base)`), where every op is a
single semantic field mutation reconstructed under the live session keys.
Algorithm 1 uses that battery as `Fuzz`; each op is its own mutation axis,
so `Isolate` is the op's family/value.  Algorithm 2 groups ops by family
(the first token of the op name) and solves each family's behavior classes;
representative symbols carry the selected op and are registered in the
SUL's `_Symbols.extra`, so the paper learner dispatches them directly.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_DROPBEAR = os.environ.get(
    "DROPBEAR_DIR",
    os.path.join(_ROOT, "artifacts", "2026-11-07-refinefsm-full-targets",
                 "dropbear"))
for _p in (os.path.join(_ROOT, "src"), os.path.join(_ROOT, "scripts"),
           _HERE, _DROPBEAR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dropbear_profile as dp  # noqa: E402
from refinefsm.paper.adapters import (IsolateResult,  # noqa: E402
                                      ProbeObservation)
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa


def _parse_op(op: str):
    # op == "mut:<base>:<op_name>"
    parts = op.split(":", 2)
    if len(parts) != 3 or parts[0] != "mut":
        raise ValueError(f"bad SSH mutation op {op!r}")
    return parts[1], parts[2]


def _family(op_name: str) -> str:
    return op_name.split("_", 1)[0]


class PaperDropbearSul(dp.CDropbearStageSul):
    """Dropbear SUL that turns teacher reconstruction refusals into a
    deterministic observation instead of killing the learner run."""

    def _dispatch(self, symbol, trace=False):
        prev_var = self._last_var_hex
        try:
            return super()._dispatch(symbol, trace)
        except Exception as exc:  # WireFormatError / ProtocolStateError
            prev = ""
            if prev_var:
                projected = self._project({"var": prev_var})
                prev = str(projected.get("var", ""))
            return {"out": f"teacher_error:{type(exc).__name__}",
                    "err": type(exc).__name__, "var": prev}


# Semantic V_state axes from the documented Dropbear layout (vcand.json):
# requirenext/ignorenext, KEX NEWKEYS sent/recv, auth done/methods,
# init_done.
DEFAULT_PROJECTION = [32, 33, 24, 28, 128, 116, 56, 51, 47]


class DropbearPaperTarget:
    protocol = "ssh"
    role = "server"
    name = "dropbear"
    cell = "dropbear-2024.86"

    def __init__(self, binary: str, host_key: str, host_public: str,
                 authorized_keys: str, *, sigma0=None, q0=None,
                 projection=None) -> None:
        self._projection = list(projection or DEFAULT_PROJECTION)
        self.sul = PaperDropbearSul(
            binary, host_key, host_public, authorized_keys,
            projection=self._projection, full_mode="sequence")
        self.reps = {}
        self._sigma0 = list(sigma0 or dp.BASE_SYMBOLS)
        if q0 is None:
            spine = (
                ((), "KexInit"),
                (("KexInit",), "KexEcdhInit"),
                (("KexInit", "KexEcdhInit"), "NewKeys"),
                (("KexInit", "KexEcdhInit", "NewKeys"), "ServiceRequest"),
            )
            self._q0 = {f"q{i}": (tuple(acc), base)
                        for i, (acc, base) in enumerate(spine)}
        else:
            self._q0 = {str(k): (tuple(v[0]), str(v[1]))
                        for k, v in dict(q0).items()}
        self.sul.initial_sigma = self._initial_sigma

    def restore_mode(self):
        return "replay"

    def q0_accesses(self):
        return {q: list(v[0]) for q, v in self._q0.items()}

    def sigma0(self):
        return list(self._sigma0)

    def state_variables(self):
        return [f"var_byte_{off}" for off in self._projection]

    # -- session helpers ------------------------------------------------
    def _replay(self, q: str):
        access, _base = self._q0[q]
        self.sul.session.reset()
        self.sul._fresh()
        last = None
        for name in access:
            last = self.sul._dispatch(name)
        return last

    def _initial_sigma(self) -> str:
        self.sul.session.reset()
        self.sul._fresh()
        obs = self.sul.snapshot()
        return str(obs.get("var", "")) if isinstance(obs, dict) else ""

    def sigma_pre(self, q: str) -> str:
        last = self._replay(q)
        if last is None:
            last = self.sul.snapshot()
        return str(last.get("var", "")) if isinstance(last, dict) else ""

    # -- synthetic op-index message model ------------------------------
    def message_model(self, alpha: str) -> MessageSpec:
        ops = [op for op, _spec in dp.mutants(alpha)]
        families: dict[str, list[int]] = {}
        for i, op in enumerate(ops):
            families.setdefault(_family(op), []).append(i)
        fields = tuple(
            FieldSpec(family, 0, 1, legal=((0, len(idx) - 1),),
                      synthetic=True)
            for family, idx in sorted(families.items()))
        return MessageSpec(alpha, b"\x00", fields)

    def baseline(self, q: str, alpha: str) -> bytes:
        return b"\x00"

    def fuzz(self, q: str, alpha: str):
        # The SSH teacher can only reconstruct mutants for the message that
        # is valid in this state (the profile's spine base); other alphabet
        # symbols are out-of-order and would raise WireFormatError.
        _access, base = self._q0[q]
        if alpha != base:
            return []
        out = []
        ops = dp.mutants(alpha)
        for op_name, spec in ops:
            family = _family(op_name)
            members = [o for o, _ in ops if _family(o) == family]
            idx = members.index(op_name)
            out.append(Mutation(
                op=f"mut:{alpha}:{op_name}",
                changes=((family, bytes([idx])),), plaintext=b""))
        return out

    def partition_mutation(self, q: str, alpha: str,
                           field: str, value: int) -> Mutation:
        ops = [op for op, _spec in dp.mutants(alpha)
               if _family(op) == field]
        op_name = ops[int(value) % len(ops)]
        return Mutation(op=f"mut:{alpha}:{op_name}",
                        changes=((field, bytes([int(value)])),),
                        plaintext=b"")

    def isolate(self, q: str, alpha: str, mutation: Mutation,
                sigma_pre: str, sigma_m: str):
        base, op_name = _parse_op(mutation.op)
        family = _family(op_name)
        members = [o for o, _ in dp.mutants(base)
                   if _family(o) == family]
        return IsolateResult(field=family,
                             value=members.index(op_name),
                             baseline_value=0)

    # -- probe ----------------------------------------------------------
    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        base, op_name = _parse_op(mutation.op)
        spec = next(s for o, s in dp.mutants(base) if o == op_name)
        last = self._replay(q)
        if last is None:
            last = self.sul.snapshot()
        pre_sigma = (str(last.get("var", ""))
                     if isinstance(last, dict) else "")
        try:
            obs = self.sul._dispatch(spec)
        except Exception as exc:  # teacher reconstruction refused this op
            return ProbeObservation(
                out="teacher_error", err=type(exc).__name__,
                sigma=pre_sigma,
                raw_var=None, sent=None, restore_mode="replay",
                run_id=self.sul.runs)
        if not isinstance(obs, dict):
            obs = {"out": str(obs)}
        return ProbeObservation(
            out=str(obs.get("out")), err=obs.get("err"),
            sigma=str(obs.get("var", "")), raw_var=obs.get("var"),
            sent=None, restore_mode="replay", run_id=self.sul.runs)

    # -- learner symbols ------------------------------------------------
    def register_representative(self, symbol) -> None:
        self.reps[symbol.name] = symbol
        base = symbol.alpha
        family = symbol.field
        members = [o for o, _ in dp.mutants(base)
                   if _family(o) == family]
        if not members:
            return
        op_name = members[int(symbol.representative) % len(members)]
        spec = next(s for o, s in dp.mutants(base) if o == op_name)
        # _Symbols copies the extra dict at construction; register in the
        # mapping the learner actually indexes (and in _extra for probes).
        self.sul._extra[symbol.name] = spec
        self.sul.symbols.extra[symbol.name] = spec

    def learning_sul(self, names):
        return self.sul

    def edge_context(self, edge, hypothesis=None):
        return {}
