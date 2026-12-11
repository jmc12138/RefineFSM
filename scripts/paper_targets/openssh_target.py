"""OpenSSH 9.9p1 SSH-server PaperTarget adapter.

Same paper-method adaptation as Dropbear/libssh/libssh2: the profile's
executed alphabet and live mutant battery are Fuzz; each op is a mutation
axis; Algorithm 2 groups ops by family; representatives are registered in
`_Symbols.extra` as `MutantSpec`s.  Sigma is selected by LAYOUT region NAME
(projection.py), not hard-coded offsets, so harness counters such as
auth.attempt / auth.failures / dispatch_skip_packets can never enter Eq. 1.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_OPENSSH = os.environ.get(
    "OPENSSH_DIR",
    os.path.join(_ROOT, "artifacts", "2026-11-07-refinefsm-full-targets",
                 "openssh"))
for _p in (os.path.join(_ROOT, "src"), os.path.join(_ROOT, "scripts"),
           _HERE, _OPENSSH, os.path.join(_OPENSSH, "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import openssh_profile as op  # noqa: E402
import projection as pj  # noqa: E402
from refinefsm.paper.adapters import (IsolateResult,  # noqa: E402
                                      ProbeObservation)
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa


def _parse_op(op_name: str):
    parts = op_name.split(":", 2)
    if len(parts) != 3 or parts[0] != "mut":
        raise ValueError(f"bad SSH mutation op {op_name!r}")
    return parts[1], parts[2]


def _family(op_name: str) -> str:
    return op_name.split("-", 1)[0]


class PaperOpenSSHSul(op.COpenSSHStageSul):
    """OpenSSH SUL that turns teacher reconstruction refusals into a
    deterministic observation instead of killing the learner run."""

    def _dispatch(self, symbol, trace=False):
        prev_var = self._last_var_hex
        try:
            return super()._dispatch(symbol, trace)
        except Exception as exc:
            prev = ""
            if prev_var and self._projection:
                prev = "".join(prev_var[2 * off:2 * off + 2]
                               for off in self._projection
                               if 2 * off + 2 <= len(prev_var))
            return {"out": f"teacher_error:{type(exc).__name__}",
                    "err": str(exc), "var": prev}


class OpenSSHPaperTarget:
    protocol = "ssh"
    role = "server"
    name = "openssh"
    cell = "openssh-9.9p1"

    def __init__(self, binary: str, host_key: str, host_public: str,
                 authorized_keys: str, *, sigma0=None, q0=None,
                 projection_names=None) -> None:
        self.sul = PaperOpenSSHSul(binary, host_key, host_public,
                                   authorized_keys, full_mode="sequence")
        # Parse LAYOUT before selecting the projection: names, not offsets.
        self.sul._ensure()
        names = list(projection_names or pj.SEMANTIC_AXES["openssh"])
        pj.reject_counters(names, pj.KNOWN_COUNTERS["openssh"])
        self._projection = pj.projection_offsets(self.sul.layout, names)
        self.sul._projection = list(self._projection)
        self.reps = {}
        self._sigma0 = list(sigma0 or op.BASE_SYMBOLS[:8])
        if q0 is None:
            spine = list(op.SPINE.items())[:4]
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
        return [f"var_byte_{off}" for off in self._projection]

    def _replay(self, q: str):
        access, _base = self._q0[q]
        self.sul.session.reset()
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
        ops = [op_name for op_name, _spec in op.mutants(alpha)]
        families: dict[str, list[int]] = {}
        for i, op_name in enumerate(ops):
            families.setdefault(_family(op_name), []).append(i)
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
        ops = op.mutants(alpha)
        for op_name, _spec in ops:
            family = _family(op_name)
            members = [o for o, _ in ops if _family(o) == family]
            out.append(Mutation(
                op=f"mut:{alpha}:{op_name}",
                changes=((family, bytes([members.index(op_name)])),),
                plaintext=b""))
        return out

    def partition_mutation(self, q: str, alpha: str,
                           field: str, value: int) -> Mutation:
        ops = [o for o, _ in op.mutants(alpha) if _family(o) == field]
        op_name = ops[int(value) % len(ops)]
        return Mutation(op=f"mut:{alpha}:{op_name}",
                        changes=((field, bytes([int(value)])),),
                        plaintext=b"")

    def isolate(self, q: str, alpha: str, mutation: Mutation,
                sigma_pre: str, sigma_m: str):
        base, op_name = _parse_op(mutation.op)
        family = _family(op_name)
        members = [o for o, _ in op.mutants(base) if _family(o) == family]
        return IsolateResult(field=family,
                             value=members.index(op_name),
                             baseline_value=0)

    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        base, op_name = _parse_op(mutation.op)
        spec = next(s for o, s in op.mutants(base) if o == op_name)
        last = self._replay(q)
        pre_sigma = (str(last.get("var", ""))
                     if isinstance(last, dict) else "")
        try:
            obs = self.sul._dispatch(spec)
        except Exception as exc:
            return ProbeObservation(
                out="teacher_error", err=str(exc), sigma=pre_sigma,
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
        members = [o for o, _ in op.mutants(base)
                   if _family(o) == symbol.field]
        if not members:
            return
        op_name = members[int(symbol.representative) % len(members)]
        spec = next(s for o, s in op.mutants(base) if o == op_name)
        self.sul._extra[symbol.name] = spec
        self.sul.symbols.extra[symbol.name] = spec

    def learning_sul(self, names):
        return self.sul

    def edge_context(self, edge, hypothesis=None):
        return {}
