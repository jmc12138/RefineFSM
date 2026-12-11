"""libssh2 1.11.1 SSH-client PaperTarget adapter.

Same paper-method adaptation as the Dropbear/libssh SSH cells: the
profile's executed alphabet and live mutant battery are Fuzz; each op is a
mutation axis; Algorithm 2 groups ops by family; representatives are
registered in `_Symbols.extra` as `MutantSpec`s.  Sigma uses the documented
libssh2 V_state bytes (flags, burn_optimistic_kexinit, kex_strict,
kexinit_state, fullpacket_state/type, kex state/exchange_state).
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_LIBSSH2 = os.environ.get(
    "LIBSSH2_DIR",
    os.path.join(_ROOT, "artifacts", "2026-11-07-refinefsm-full-targets",
                 "libssh2", "integration"))
for _p in (os.path.join(_ROOT, "src"), os.path.join(_ROOT, "scripts"),
           _HERE, _LIBSSH2):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import libssh2_profile as lp  # noqa: E402
from projection import SEMANTIC_AXES, projection_offsets  # noqa: E402
from refinefsm.paper.adapters import (IsolateResult,  # noqa: E402
                                      ProbeObservation)
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa

DEFAULT_PROJECTION = [16, 28, 60, 196, 204, 88, 128, 136]


def _parse_op(op: str):
    parts = op.split(":", 2)
    if len(parts) != 3 or parts[0] != "mut":
        raise ValueError(f"bad SSH mutation op {op!r}")
    return parts[1], parts[2]


def _family(op_name: str) -> str:
    return op_name.split("-", 1)[0]


class PaperLibssh2Sul(lp.CLibssh2StageSul):
    _proj_names = None
    _proj_done = False

    def _fresh(self):
        ret = super()._fresh()
        if self._proj_names and not self._proj_done:
            self.projection_offsets = tuple(projection_offsets(
                self.layout, self._proj_names))
            self._proj_done = True
        return ret

    def _dispatch(self, symbol, trace=False):
        prev_var = self._last_var_hex
        try:
            return super()._dispatch(symbol, trace)
        except Exception as exc:
            prev = ""
            if prev_var and self.projection_offsets:
                prev = "".join(prev_var[2 * off:2 * off + 2]
                               for off in self.projection_offsets
                               if 2 * off + 2 <= len(prev_var))
            return {"out": f"teacher_error:{type(exc).__name__}",
                    "err": type(exc).__name__, "var": prev}


class Libssh2PaperTarget:
    protocol = "ssh"
    role = "client"
    name = "libssh2"
    cell = "libssh2-1.11.1"

    def __init__(self, binary: str, *, sigma0=None, q0=None,
                 projection=None, projection_names=None) -> None:
        self._projection = list(projection or DEFAULT_PROJECTION)
        names = list(projection_names or SEMANTIC_AXES["libssh2"])
        self._projection_names = names
        self.sul = lp.make_sul(binary, projection_offsets=None,
                               full_mode="sequence")
        self.sul._proj_names = names
        self.reps = {}
        self._sigma0 = list(sigma0 or lp.BASE_SYMBOLS)
        if q0 is None:
            spine = list(lp.SPINE.items())[:4]
            self._q0 = {f"q{i}": (tuple(acc), base)
                        for i, (acc, (base, _pi)) in enumerate(spine)}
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
        return list(self._projection_names)

    def _replay(self, q: str):
        access, _base = self._q0[q]
        self.sul._fresh()
        last = None
        for name in access:
            last = self.sul._dispatch(name)
        return last

    def _initial_sigma(self) -> str:
        self.sul._fresh()
        obs = self.sul._dispatch(b"")
        return str(obs.get("var", "")) if isinstance(obs, dict) else ""

    def sigma_pre(self, q: str) -> str:
        last = self._replay(q)
        if last is None:
            last = self.sul._dispatch(b"")
        return str(last.get("var", "")) if isinstance(last, dict) else ""

    def message_model(self, alpha: str) -> MessageSpec:
        ops = [op for op, _spec in lp.mutants(alpha)]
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
        _access, base = self._q0[q]
        if alpha != base:
            return []
        out = []
        ops = lp.mutants(alpha)
        for op_name, spec in ops:
            family = _family(op_name)
            members = [o for o, _ in ops if _family(o) == family]
            idx = members.index(op_name)
            out.append(Mutation(op=f"mut:{alpha}:{op_name}",
                                changes=((family, bytes([idx])),),
                                plaintext=b""))
        return out

    def partition_mutation(self, q: str, alpha: str,
                           field: str, value: int) -> Mutation:
        ops = [op for op, _spec in lp.mutants(alpha)
               if _family(op) == field]
        op_name = ops[int(value) % len(ops)]
        return Mutation(op=f"mut:{alpha}:{op_name}",
                        changes=((field, bytes([int(value)])),),
                        plaintext=b"")

    def isolate(self, q: str, alpha: str, mutation: Mutation,
                sigma_pre: str, sigma_m: str):
        base, op_name = _parse_op(mutation.op)
        family = _family(op_name)
        members = [o for o, _ in lp.mutants(base)
                   if _family(o) == family]
        return IsolateResult(field=family,
                             value=members.index(op_name),
                             baseline_value=0)

    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        base, op_name = _parse_op(mutation.op)
        spec = next(s for o, s in lp.mutants(base) if o == op_name)
        last = self._replay(q)
        pre_sigma = (str(last.get("var", ""))
                     if isinstance(last, dict) else "")
        try:
            obs = self.sul._dispatch(spec)
        except Exception as exc:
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

    def register_representative(self, symbol) -> None:
        self.reps[symbol.name] = symbol
        base = symbol.alpha
        family = symbol.field
        members = [o for o, _ in lp.mutants(base)
                   if _family(o) == family]
        if not members:
            return
        op_name = members[int(symbol.representative) % len(members)]
        spec = next(s for o, s in lp.mutants(base) if o == op_name)
        self.sul.symbols.extra[symbol.name] = spec

    def learning_sul(self, names):
        return self.sul

    def edge_context(self, edge, hypothesis=None):
        return {}
