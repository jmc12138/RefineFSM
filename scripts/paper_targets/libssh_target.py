"""libssh 0.11.2 SSH PaperTarget adapter.

Same paper-method adaptation as Dropbear: the profile's executed alphabet
and live mutant battery are Fuzz; each op is a mutation axis; Algorithm 2
groups ops by family; representatives are registered in `_StageSymbols`.
libssh-specific: `_StageSymbols` resolves a mutation to wire bytes, so the
adapter resolves before dispatch; projection uses the documented libssh
V_state bytes (session_state, dh_state, session_flags, connected,
auth_state, auth_service_state, auth_supported_methods, server auth flags).
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_LIBSSH = os.environ.get(
    "LIBSSH_DIR",
    os.path.join(_ROOT, "artifacts", "2026-11-07-refinefsm-full-targets",
                 "libssh"))
for _p in (os.path.join(_ROOT, "src"), os.path.join(_ROOT, "scripts"),
           _HERE, _LIBSSH):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import libssh_profile as lp  # noqa: E402
from refinefsm.paper.adapters import (IsolateResult,  # noqa: E402
                                      ProbeObservation)
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa

# Semantic axes from the v3 LAYOUT (byte offsets):
#   session_state(0), dh_state(4), session_flags(8), connected(20),
#   auth_state(44), auth_service_state(40), auth_supported_methods(48),
#   server_authenticated(269), server_signed_auth_success(277).
# NOT included: send_seq/recv_seq, alive/extensions/pending_call_state
# (per-call scratch), auth_current_method (diagnostic), and especially
# server_pubkey_queries(273) — a test-harness COUNTER that increments on
# every public-key query and made repeated UserAuthPublicKeyQuery prefixes
# explode the paper L* table (the 1M-run incomplete gate, 2026-11-11).
DEFAULT_PROJECTION = [0, 4, 8, 20, 44, 40, 48, 269, 277]


def _parse_op(op: str):
    parts = op.split(":", 2)
    if len(parts) != 3 or parts[0] != "mut":
        raise ValueError(f"bad SSH mutation op {op!r}")
    return parts[1], parts[2]


def _family(op_name: str) -> str:
    return op_name.split("-", 1)[0]


class PaperLibsshSul(lp.CLibsshStageSul):
    """libssh SUL that turns teacher refusals into deterministic
    observations instead of killing the learner run."""

    def _dispatch(self, wire):
        prev_var = self._last_var_hex
        try:
            return super()._dispatch(wire)
        except Exception as exc:
            prev = ""
            if prev_var and self.projection_offsets:
                prev = "".join(prev_var[2 * off:2 * off + 2]
                               for off in self.projection_offsets
                               if 2 * off + 2 <= len(prev_var))
            return {"out": f"teacher_error:{type(exc).__name__}",
                    "err": type(exc).__name__, "var": prev}


class LibsshPaperTarget:
    protocol = "ssh"
    role = "server"
    name = "libssh"
    cell = "libssh-0.11.2"

    def __init__(self, binary: str, *, sigma0=None, q0=None,
                 projection=None) -> None:
        self._projection = list(projection or DEFAULT_PROJECTION)
        self.sul = lp.make_sul(binary,
                               projection_offsets=self._projection,
                               full_mode="sequence")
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
        return [f"var_byte_{off}" for off in self._projection]

    def _replay(self, q: str):
        access, _base = self._q0[q]
        self.sul.session.reset()
        self.sul._fresh()
        last = None
        for name in access:
            wire = self.sul.symbols[name]
            last = self.sul._dispatch(wire)
        return last

    def _initial_sigma(self) -> str:
        self.sul.session.reset()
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
            wire = self.sul._resolve_mutation(spec)
            obs = self.sul._dispatch(wire)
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
        self.sul.symbols.extra[symbol.name] = lp.SSHMutation(base, op_name)

    def learning_sul(self, names):
        return self.sul

    def edge_context(self, edge, hypothesis=None):
        return {}
