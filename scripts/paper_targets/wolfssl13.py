"""wolfSSL TLS 1.3 PaperTarget adapter.

Reuses `paper_alphabet_tls13.CTls13Sul` (TLS 1.3 dynamic teacher) and the
v3 harness (`harness_wolfssl_v3_13`), which prints a one-shot LAYOUT line
and a region-concatenated VAR dump.  The projection keeps the six
progress regions (acceptState, handShakeState, serverState,
handShakeDone, msgsReceived, encryptionOn); peerAuthGood stays inside the
opaque `options` region and is a later increment (transition rules use the
edge output/context instead).

Static TLS 1.3 probes are plaintext records (outer type 22); dynamic
symbols (finished_13, appdata_13, ...) are encrypted records (outer type
23) resolved against the live key schedule.  Field mutation covers the
outer record header and, for plaintext handshake records, the handshake
type/length and ClientHello/CertificateVerify fields.  Encrypted inner
handshakes are opaque in this increment.
"""

from __future__ import annotations

import os
import select
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
sys.path.insert(0, _HERE)

from refinefsm.paper.adapters import (ProbeObservation,  # noqa: E402
                                      register_target)
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa
from learn_wolfssl_var import CVarSul  # noqa: E402
from learn_wolfssl_hs_full import SYMBOLS, _DynSymbols  # noqa: E402
import paper_alphabet_tls13 as a13  # noqa: E402
from wolfssl import _PaperSymbols  # noqa: E402
from tls_labels import annotate_alert  # noqa: E402

_TLS13_SIG_REGIONS = ("acceptState", "handShakeState", "serverState",
                      "handShakeDone", "encryptionOn")


class _WolfsslTls13Sul(a13.CTls13Sul):
    """CTls13Sul + capture of the harness's one-shot LAYOUT line and
    projection of the noisy raw VAR dump onto the semantic sigma axes.

    The raw v3 dump contains session random/key/IV bytes, so a learner
    cell built on it never compares equal.  ``_outcome`` replaces the
    observation's ``var`` with the projected sigma; the raw dump is kept
    on ``last_raw_var`` for artifacts.
    """

    layout = None
    projects_var = True
    last_raw_var = None

    def _outcome(self, fields):
        sent = fields.get("sent") if fields else None
        obs = super()._outcome(fields)
        if isinstance(obs, dict):
            if "var" in obs:
                self.last_raw_var = obs["var"]
                obs["var"] = project_layout_var(self, obs["var"])
            if sent:
                obs["out"] = annotate_alert(str(obs.get("out")), sent)
        return obs

    def _read_block(self, timeout):
        proc = self._ensure()
        fields, pcs = {}, []
        while True:
            while b"\n" not in self._buf:
                ready, _, _ = select.select([proc.stdout], [], [], timeout)
                if not ready:
                    self._dead = True
                    self._restart()
                    return None
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    self._dead = True
                    self._restart()
                    return None
                self._buf += chunk
            line, self._buf = self._buf.split(b"\n", 1)
            line = line.decode("ascii", "replace").rstrip("\r")
            if line == "END":
                return fields, pcs
            if line.startswith("LAYOUT"):
                layout = {}
                order = []
                for tok in line.split()[1:]:
                    parts = tok.rsplit(":", 2)
                    if len(parts) != 3:
                        continue
                    name, off, ln = parts
                    try:
                        layout[name] = (int(off), int(ln))
                    except ValueError:
                        continue
                    order.append(name)
                self.layout = {"regions": layout, "order": order}
            elif line.startswith("EVT "):
                pcs.append(line.split()[1])
            elif line.startswith("ERR "):
                fields["err_extra"] = line.split()[1]
            elif line.startswith("VAR "):
                self._last_var_hex = line.split()[1]
            elif line.startswith("RET "):
                parts = line.split()
                fields["ret"] = int(parts[1])
                fields["err"] = (parts[3] if parts[3] == "BUDGET"
                                 else int(parts[3]))
                for i, p in enumerate(parts):
                    if p == "SENT":
                        fields["sent"] = (None if parts[i + 1] == "-"
                                          else parts[i + 1])


def project_layout_var(sul, var_hex):
    if not var_hex or var_hex == "-":
        return ""
    layout = getattr(sul, "layout", None)
    if not layout:
        return var_hex
    out = []
    for name in _TLS13_SIG_REGIONS:
        loc = layout["regions"].get(name)
        if loc is None:
            continue
        off, ln = loc
        out.append(var_hex[2 * off:2 * (off + ln)])
    return "".join(out) if out else var_hex


def _tls13_fields(wire: bytes) -> list[FieldSpec]:
    if len(wire) < 5:
        return []
    fields = [
        FieldSpec("record_type", 0, 1, kind="enum",
                  legal=((20, 24),),
                  enum=(("ccs", 20), ("alert", 21), ("handshake", 22),
                        ("appdata", 23))),
        FieldSpec("record_version", 1, 2, legal=((0x0301, 0x0303),)),
        FieldSpec("record_len", 3, 2, length_of_start=5),
    ]
    if wire[0] == 22 and len(wire) >= 9:
        fields.append(FieldSpec("handshake_type", 5, 1, kind="enum",
                                enum=(("client_hello", 1),
                                      ("certificate", 11),
                                      ("certificate_request", 13),
                                      ("certificate_verify", 15),
                                      ("finished", 20),
                                      ("key_update", 24))))
        fields.append(FieldSpec("handshake_len", 6, 3,
                                length_of_start=9))
        hs_type = wire[5]
        if hs_type == 1 and len(wire) >= 11:
            fields.append(FieldSpec("client_version", 9, 2,
                                    legal=((0x0303, 0x0303),)))
        elif hs_type == 15 and len(wire) >= 13:
            fields.append(FieldSpec("sig_scheme", 9, 2,
                                    legal=((0x0403, 0x0807),)))
            fields.append(FieldSpec("sig_len", 11, 2))
    return fields


@register_target("wolfssl-tls13")
class WolfsslTls13Target:
    name = "wolfssl-tls13"
    protocol = "tls13"
    role = "server"
    cell = "wolfssl-5.9.4-tls13"

    def __init__(self, binary: str = "/root/c-work/harness_wolfssl_v3_13",
                 cert: str = ("/root/c-work/wolfssl-5.9.4-stable/"
                              "certs/server-cert.pem"),
                 key: str = ("/root/c-work/wolfssl-5.9.4-stable/"
                             "certs/server-key.pem"),
                 *, sigma0=None, q0=None,
                 ed_binary: str = "/root/c-work/harness_wolfssl_ed",
                 ed_head_binary: str = "/root/c-work/harness_wolfssl_ed_head16",
                 full_mode: str = "sequence") -> None:
        a13.install()
        self.binary = binary
        self.cert = cert
        self.key = key
        self.ed_binary = ed_binary
        self.ed_head_binary = ed_head_binary
        self.sul = _WolfsslTls13Sul(binary, cert, key,
                                    full_mode=full_mode)
        self.reps = {}
        self._sigma0 = list(sigma0 or (
            "clienthello_13", "ccs_compat", "finished_13",
            "appdata_13", "certificate_13", "certificate_request_13",
            "server_hello_13", "keyupdate0_13", "alert_13",
            "pha_cert_13", "pha_certverify_13", "pha_finished_13"))
        self._q0 = dict(q0 or {
            "q0": (),
            "q1": ("clienthello_13",),
            "q2": ("clienthello_13", "ccs_compat"),
            "q3": ("clienthello_13", "ccs_compat", "finished_13"),
        })
        self.sul.initial_sigma = self._initial_sigma

    def q0_accesses(self):
        return dict(self._q0)

    def sigma0(self):
        return list(self._sigma0)

    def restore_mode(self):
        return "replay"

    def state_variables(self):
        return list(_TLS13_SIG_REGIONS)

    def _project(self, obs):
        if not isinstance(obs, dict):
            return ""
        if getattr(self.sul, "projects_var", False):
            return str(obs.get("var") or "")
        return project_layout_var(self.sul, obs.get("var"))

    def _initial_sigma(self) -> str:
        self.sul.session.reset()
        self.sul._fresh()
        return self._project(self.sul._dispatch(b""))

    def _replay(self, q: str):
        access = self._q0[q]
        self.sul.session.reset()
        self.sul._fresh()
        last = None
        for name in access:
            last = self.sul._dispatch(self.sul.symbols[name])
        return last

    def sigma_pre(self, q: str) -> str:
        last = self._replay(q)
        if last is None:
            last = self.sul._dispatch(b"")
        return self._project(last)

    def message_model(self, alpha: str) -> MessageSpec:
        wire = SYMBOLS[alpha]
        if isinstance(wire, str):
            wire = bytes.fromhex(wire)
        return MessageSpec(alpha, wire, tuple(_tls13_fields(wire)))

    def baseline(self, q: str, alpha: str) -> bytes:
        if alpha not in a13.DYNAMIC13:
            wire = SYMBOLS[alpha]
            return wire if isinstance(wire, bytes) else bytes.fromhex(wire)
        self._replay(q)
        wire = self.sul.symbols[alpha]
        return wire if isinstance(wire, bytes) else bytes.fromhex(wire)

    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        self._replay(q)
        wire = mutation.plaintext
        self.sul.session.last_dynamic = bool(wire) and wire[0] == 23
        obs = self.sul._dispatch(wire)
        if not isinstance(obs, dict):
            obs = {"out": str(obs)}
        return ProbeObservation(
            out=str(obs.get("out")), err=obs.get("err"),
            sigma=self._project(obs),
            raw_var=getattr(self.sul, "last_raw_var", None),
            sent=None, restore_mode="replay", run_id=self.sul.runs)

    def register_representative(self, symbol) -> None:
        self.reps[symbol.name] = symbol
        self.sul.symbols = _PaperSymbols(self, _DynSymbols(self.sul.session))

    def learning_sul(self, names):
        self.sul.symbols = _PaperSymbols(self, _DynSymbols(self.sul.session))
        return self.sul

    def edge_context(self, edge, hypothesis=None):
        accesses = (hypothesis or {}).get("accesses", {})
        acc = accesses.get(edge.get("from"), [])
        requested = any("certificate_request" in str(a) for a in acc)
        seen_cert = any(("pha_cert_13" in str(a) or
                            "certificate_13" in str(a)) for a in acc)
        return {"server_sent_certificate_request": requested,
                "pha_requested": requested or any(
                    "finished_13" in str(a) for a in acc),
                "client_certificate_seen": seen_cert,
                "access": list(acc)}

    def replay_scenario(self, rule):
        """RFC 8446 §8.1 0-RTT anti-replay check via the existing scenario
        SUL (stable accepts the replay -> risk; head rejects -> fixed)."""
        try:
            from learn_tls13_0rtt_anti_replay import ORttSul
        except Exception as exc:  # pragma: no cover - scripts unavailable
            return {"observed": "abstained", "reason": str(exc),
                    "attempts": getattr(rule, "repeat", 2)}
        results = {}
        for label, binary in (("stable", self.ed_binary),
                              ("head", self.ed_head_binary)):
            try:
                sul = ORttSul(label, binary)
                results[label] = {"label": str(sul.step("replay"))}
            except Exception as exc:  # noqa: BLE001
                results[label] = {"label": f"error:{type(exc).__name__}",
                                  "reason": str(exc)}
        stable = str(results.get("stable", {}).get("label", ""))
        head = str(results.get("head", {}).get("label", ""))
        if "gotok" in stable:
            observed = "accept"
        elif stable == "reject":
            observed = "reject"
        else:
            observed = "abstained"
        return {"observed": observed, "stable": stable, "head": head,
                "attempts": getattr(rule, "repeat", 2),
                "binary": self.ed_binary,
                "head_binary": self.ed_head_binary,
                "scenario": "same early-data bytes fed twice"}
