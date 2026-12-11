"""wolfSSL TLS 1.2 PaperTarget adapter.

Reuses the existing C SUL (`scripts/learn_wolfssl_var.CVarSul`) and the real
record test mapper (`scripts/learn_wolfssl_hs_full._Session`): probes replay
the state `q` on a fresh harness session, then send one mutated **wire**
record.  The paper's plaintext field model is instantiated over the record:
record type/version/length, handshake type/length and the ClientHello
version are mutable; ciphertext bodies stay opaque (mutation of the inner
handshake of an encrypted record needs decryption/re-encryption and is a
later increment).

Restore mode is ``replay`` (NEW + access prefix); the v3 harness `SNAP`
fork command is a later increment.  Sigma is the projected V_state from the
harness VAR line: acceptState, handShakeState, serverState, handShakeDone,
msgsReceived and encryptionOn.  The sticky `error`/alert registers are
excluded (counter/register-like; they would split every error path).
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from refinefsm.paper.adapters import (ProbeObservation,  # noqa: E402
                                      register_target)
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa
from learn_wolfssl_var import CVarSul  # noqa: E402
from learn_wolfssl_hs_full import (SYMBOLS, DYNAMIC, _DynSymbols,  # noqa
                                    _Session)
from tls_labels import annotate_alert  # noqa: E402


class _WolfsslTls12Sul(CVarSul):
    """CVarSul + TLS alert labels in the outcome (for compliance)."""

    def _outcome(self, fields):
        sent = fields.get("sent") if fields else None
        obs = super()._outcome(fields)
        if isinstance(obs, dict) and sent:
            obs["out"] = annotate_alert(str(obs.get("out")), sent)
        return obs

# harness_wolfssl_var VAR layout (learn_wolfssl_var.FIELDS):
# 0 acceptState(1), 1 handShakeState(1), 2 serverState(1), 3 handShakeDone(1),
# 4 msgsReceived(2), 5 encryptionOn(1), 6 aesCtx(1), 7 cipherType(1),
# 8 error(2), 9 pendingAlert.code(1), 10 pendingAlert.level(1).
_VAR_FIELDS = (
    ("acceptState", 1), ("handShakeState", 1), ("serverState", 1),
    ("handShakeDone", 1), ("msgsReceived", 2), ("encryptionOn", 1),
    ("aesCtx", 1), ("cipherType", 1), ("error", 2),
    ("pendCode", 1), ("pendLevel", 1),
)
_VAR_OFFSETS = []
_o = 0
for _n, _w in _VAR_FIELDS:
    _VAR_OFFSETS.append(_o)
    _o += 2 * _w
# Projection: the six protocol-progress axes; the sticky error/alert
# registers are excluded (they split every error path).
_SIG_FIELDS = (0, 1, 2, 3, 4, 5)
_FIELD_NAMES = tuple(_VAR_FIELDS[i][0] for i in _SIG_FIELDS)


def project_var(var_hex: str | None) -> str:
    if not var_hex or var_hex == "-":
        return ""
    if len(var_hex) < 2 * sum(w for _n, w in _VAR_FIELDS):
        return ""
    out = []
    for idx in _SIG_FIELDS:
        start = _VAR_OFFSETS[idx]
        width = 2 * _VAR_FIELDS[idx][1]
        out.append(var_hex[start:start + width])
    return "".join(out)


def _tls_fields(wire: bytes) -> list[FieldSpec]:
    if len(wire) < 5:
        return []
    fields = [
        FieldSpec("record_type", 0, 1, kind="enum",
                  legal=((20, 24),),
                  enum=(("ccs", 20), ("alert", 21), ("handshake", 22),
                        ("appdata", 23), ("heartbeat", 24))),
        FieldSpec("record_version", 1, 2,
                  legal=((0x0301, 0x0303),)),
        FieldSpec("record_len", 3, 2, length_of_start=5),
    ]
    rtype = wire[0]
    if rtype == 20 and len(wire) >= 6:
        fields.append(FieldSpec("ccs_type", 5, 1, legal=((1, 1),)))
    elif rtype == 21 and len(wire) >= 7:
        fields.append(FieldSpec("alert_level", 5, 1, legal=((1, 2),)))
        fields.append(FieldSpec("alert_desc", 6, 1))
    elif rtype == 22 and len(wire) >= 9:
        fields.append(FieldSpec("handshake_type", 5, 1, kind="enum",
                                enum=(("hello_request", 0),
                                      ("client_hello", 1),
                                      ("certificate", 11),
                                      ("client_key_exchange", 16),
                                      ("finished", 20))))
        fields.append(FieldSpec("handshake_len", 6, 3,
                                length_of_start=9))
        hs_type = wire[5]
        if hs_type == 1 and len(wire) >= 11:
            fields.append(FieldSpec("client_version", 9, 2,
                                    legal=((0x0303, 0x0303),)))
    # record types 23 (encrypted) and anything else: header fields only.
    return fields


@register_target("wolfssl-tls12")
class WolfsslTls12Target:
    name = "wolfssl-tls12"
    protocol = "tls12"
    role = "server"
    cell = "wolfssl-5.9.4-tls12"

    def __init__(self, binary: str = "/root/c-work/harness_wolfssl_var",
                 cert: str = ("/root/c-work/wolfssl-5.9.4-stable/"
                              "certs/server-cert.pem"),
                 key: str = ("/root/c-work/wolfssl-5.9.4-stable/"
                             "certs/server-key.pem"),
                 *, sigma0=None, q0=None,
                 full_mode: str = "sequence") -> None:
        self.binary = binary
        self.cert = cert
        self.key = key
        self.sul = _WolfsslTls12Sul(binary, cert, key, full_mode=full_mode)
        self.reps = {}
        self._sigma0 = list(sigma0 or (
            "clienthello", "cke", "ccs", "finished_enc", "appdata_enc",
            "certificate", "hello_request", "alert_close", "badtag_enc"))
        self._q0 = dict(q0 or {
            "q0": (),
            "q1": ("clienthello",),
            "q2": ("clienthello", "cke"),
            "q3": ("clienthello", "cke", "ccs"),
            "q4": ("clienthello", "cke", "ccs", "finished_enc"),
        })
        # Expose the fresh-session sigma to PaperLStar's epsilon column.
        self.sul.initial_sigma = self._initial_sigma

    # -- state ----------------------------------------------------------
    def q0_accesses(self):
        return dict(self._q0)

    def sigma0(self):
        return list(self._sigma0)

    def restore_mode(self):
        return "replay"

    def state_variables(self):
        return list(_FIELD_NAMES)

    def _initial_sigma(self) -> str:
        self.sul.session.reset()
        self.sul._fresh()
        obs = self.sul._dispatch(b"")
        return project_var(obs.get("var") if isinstance(obs, dict)
                           else None)

    def _replay(self, q: str):
        """Reset + access prefix; returns the last observation (or None)."""
        access = self._q0[q]
        self.sul.session.reset()
        self.sul._fresh()
        last = None
        for name in access:
            wire = self.sul.symbols[name]
            last = self.sul._dispatch(wire)
        return last

    def sigma_pre(self, q: str) -> str:
        last = self._replay(q)
        if last is None:
            # q0 has no access: one empty RUN materializes the state.
            last = self.sul._dispatch(b"")
        return project_var(last.get("var") if isinstance(last, dict)
                           else None)

    # -- message model --------------------------------------------------
    def message_model(self, alpha: str) -> MessageSpec:
        wire = SYMBOLS[alpha]
        if isinstance(wire, str):
            wire = bytes.fromhex(wire)
        return MessageSpec(alpha, wire, tuple(_tls_fields(wire)))

    def baseline(self, q: str, alpha: str) -> bytes:
        if alpha not in DYNAMIC:
            wire = SYMBOLS[alpha]
            return wire if isinstance(wire, bytes) else bytes.fromhex(wire)
        self._replay(q)
        wire = self.sul.symbols[alpha]
        return wire if isinstance(wire, bytes) else bytes.fromhex(wire)

    # -- probe ----------------------------------------------------------
    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        self._replay(q)
        wire = mutation.plaintext
        # An encrypted record's body is not a plaintext handshake message;
        # the session flag keeps it out of the client transcript.
        self.sul.session.last_dynamic = bool(wire) and wire[0] == 23
        obs = self.sul._dispatch(wire)
        if not isinstance(obs, dict):
            obs = {"out": str(obs)}
        return ProbeObservation(
            out=str(obs.get("out")), err=obs.get("err"),
            sigma=project_var(obs.get("var")),
            raw_var=obs.get("var"), sent=None,
            restore_mode="replay", run_id=self.sul.runs)

    # -- representative registration ------------------------------------
    def register_representative(self, symbol) -> None:
        self.reps[symbol.name] = symbol
        self.sul.symbols = _PaperSymbols(self, _DynSymbols(self.sul.session))

    def learning_sul(self, names):
        self.sul.symbols = _PaperSymbols(self, _DynSymbols(self.sul.session))
        return self.sul

    def edge_context(self, edge, hypothesis=None):
        return {}


class _PaperSymbols:
    """Symbol mapping: base/dynamic names plus representative overrides."""

    def __init__(self, target: WolfsslTls12Target, base) -> None:
        self.target = target
        self.base = base

    def __getitem__(self, name: str) -> bytes:
        sym = self.target.reps.get(name)
        if sym is None:
            return self.base[name]
        wire = self.base[sym.alpha]
        model = self.target.message_model(sym.alpha)
        if wire != model.base:
            model = MessageSpec(sym.alpha, wire, model.fields)
        return model.with_override(sym.field, sym.representative)

    def __contains__(self, name):
        return name in self.target.reps or name in self.base

    def __iter__(self):
        return iter(list(self.base) + sorted(self.target.reps))

    def keys(self):
        return list(self.base.keys()) + sorted(self.target.reps)
