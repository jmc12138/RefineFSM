"""ToyFields: a planted-ground-truth protocol SUL for the paper method.

Wire (logical template; the adapter seals the body before transmission):

    record_type(1) | record_len(2) | version(1) | msg_type(1) |
    sig_alg(1) | cert_type(1) | flags(1) | payload_len(2) |
    payload(6) | mac(1)

The record header is cleartext; the body (version .. mac) is XOR-"sealed"
under a per-session key, and the MAC byte is the XOR of the body bytes
before it, mixed with the key.  The server decrypts, verifies the MAC and
routes on the fields.

Planted behavior (registered before any run):

- ``record_type`` legal {20,21,22,23,24}; any other value is SILENTLY
  ignored (no alert, no state change) — the RQ3-style deviation.
- ``sig_alg`` 0..4 makes a Finished message authenticate (0..3 are
  ILLEGAL algorithm/cert combinations but are accepted — the
  CVE-2022-25638-like missing-guard bug); 5..255 is rejected with an
  alert and no state change.
- ``version`` must be 3; other values produce a version error.
- message order: ClientHello in START -> HANDSHAKE; Finished in
  HANDSHAKE -> CONNECTED; appdata/keyupdate only in CONNECTED; close
  always -> CLOSED.

State variables: ``phase`` (0..3), ``authenticated`` (0/1), ``epoch``
(16-bit).  The snapshot is 4 bytes, so a simple string comparison is the
paper's sigma equality.
"""

from __future__ import annotations

import copy
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "..", "src"))

from refinefsm.paper.adapters import (ProbeObservation,  # noqa: E402
                                      register_target)
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa

START, HANDSHAKE, CONNECTED, CLOSED = 0, 1, 2, 3
PHASE_NAMES = {START: "START", HANDSHAKE: "HANDSHAKE",
               CONNECTED: "CONNECTED", CLOSED: "CLOSED"}

RECORD_TYPE_LEGAL = ((20, 24),)
# RFC-legal algorithm for this toy is the baseline 4; 0..3 are illegal
# combinations that the planted missing-guard bug accepts.
SIG_ALG_LEGAL = ((4, 4),)

ALPHAS = ("clienthello", "finished", "appdata", "keyupdate", "close")
MSG_TYPE = {"clienthello": 1, "finished": 2, "appdata": 8,
            "keyupdate": 16, "close": 32}

# Logical wire offsets.
RTYPE, RLEN = 0, 1
VERSION, MTYPE, SIGALG, CERTTYPE, FLAGS = 3, 4, 5, 6, 7
PLEN, PAYLOAD, MAC = 8, 10, 16
WIRE_LEN = 17


def snapshot_hex(state: dict) -> str:
    """Projected V_state: phase + authenticated only.

    ``epoch`` is deliberately NOT in sigma: it is a counter-like variable
    (unbounded on repeated keyupdates), exactly the kind §4.2's counter
    filter removes from V_state.  It still exists in the server and is
    exposed through ``raw_snapshot_hex`` for diagnostics.
    """
    return (f"{int(state['phase']):02x}"
            f"{int(bool(state['authenticated'])):02x}")


def raw_snapshot_hex(state: dict) -> str:
    epoch = int(state["epoch"]) & 0xFFFF
    return (f"{int(state['phase']):02x}"
            f"{int(bool(state['authenticated'])):02x}"
            f"{epoch:04x}")


def base_wire(alpha: str) -> bytes:
    body = bytearray(WIRE_LEN)
    body[RTYPE] = 22
    body[RLEN:RLEN + 2] = (WIRE_LEN - 3).to_bytes(2, "big")
    body[VERSION] = 3
    body[MTYPE] = MSG_TYPE[alpha]
    body[SIGALG] = 4
    body[CERTTYPE] = 0
    body[FLAGS] = 1
    body[PLEN:PLEN + 2] = (16 - 10).to_bytes(2, "big")
    body[PAYLOAD:PAYLOAD + 6] = b"abcdef"
    body[MAC] = 0
    return bytes(body)


def message_model(alpha: str) -> MessageSpec:
    fields = (
        FieldSpec("record_type", RTYPE, 1, kind="enum",
                  legal=RECORD_TYPE_LEGAL,
                  enum=(("ccs", 20), ("alert", 21), ("handshake", 22),
                        ("appdata", 23), ("heartbeat", 24))),
        FieldSpec("record_len", RLEN, 2, length_of_start=3),
        FieldSpec("version", VERSION, 1, legal=((3, 3),)),
        FieldSpec("msg_type", MTYPE, 1, kind="enum",
                  enum=tuple((k, v) for k, v in MSG_TYPE.items())),
        FieldSpec("sig_alg", SIGALG, 1, legal=SIG_ALG_LEGAL),
        FieldSpec("cert_type", CERTTYPE, 1, legal=((0, 1),)),
        FieldSpec("flags", FLAGS, 1, kind="bitfield",
                  bit_offset=1, bit_width=2),
        FieldSpec("payload_len", PLEN, 2, length_of_start=PAYLOAD,
                  length_of_end=MAC),
        FieldSpec("payload", PAYLOAD, 6, kind="bytes", mutable=False),
        FieldSpec("mac", MAC, 1, mutable=False),
    )
    return MessageSpec(alpha, base_wire(alpha), fields)


def seal(logical: bytes, key: int) -> bytes:
    body = bytearray(logical)
    mac = key
    for i in range(VERSION, MAC):
        mac ^= body[i]
    body[MAC] = mac & 0xFF
    out = bytearray(body)
    for i in range(VERSION, WIRE_LEN):
        out[i] ^= key & 0xFF
    return bytes(out)


def unseal(wire: bytes, key: int) -> bytes | None:
    if len(wire) != WIRE_LEN:
        return None
    body = bytearray(wire)
    for i in range(VERSION, WIRE_LEN):
        body[i] ^= key & 0xFF
    mac = key
    for i in range(VERSION, MAC):
        mac ^= body[i]
    if body[MAC] != (mac & 0xFF):
        return None
    return bytes(body)


class ToyFieldsServer:
    """Pure-Python reference implementation of the planted target."""

    def __init__(self, key: int = 0xA5):
        self.key = key & 0xFF
        self.phase = START
        self.authenticated = 0
        self.epoch = 0

    def state(self) -> dict:
        return {"phase": self.phase,
                "authenticated": self.authenticated,
                "epoch": self.epoch}

    def handle_wire(self, wire: bytes) -> dict:
        if len(wire) < 3:
            return {"out": "truncated"}
        rtype = wire[0]
        if rtype not in range(20, 25):
            return {"out": "silent"}  # planted: no alert, no state change
        if len(wire) != WIRE_LEN:
            return {"out": "length_error"}
        declared = int.from_bytes(wire[1:3], "big")
        if declared != len(wire) - 3:
            return {"out": "length_error"}
        plain = unseal(wire, self.key)
        if plain is None:
            return {"out": "bad_mac"}
        version = plain[VERSION]
        if version != 3:
            return {"out": "version_error"}
        mtype = plain[MTYPE]
        sig_alg = plain[SIGALG]
        cert_type = plain[CERTTYPE]
        if cert_type not in (0, 1):
            return {"out": "cert_error"}
        if mtype == 1:  # ClientHello
            if self.phase != START:
                return {"out": "unexpected"}
            self.phase = HANDSHAKE
            return {"out": "server_hello"}
        if mtype == 2:  # Finished
            if self.phase != HANDSHAKE:
                return {"out": "unexpected"}
            if sig_alg > 4:
                return {"out": "alert"}  # illegal algorithm -> alert
            # The planted bug: 0..3 (illegal combinations) authenticate
            # exactly like the legal 4.
            self.phase = CONNECTED
            self.authenticated = 1
            self.epoch = 1
            return {"out": "connected"}
        if mtype == 8:  # appdata
            if self.phase != CONNECTED:
                return {"out": "unexpected"}
            return {"out": "data"}
        if mtype == 16:  # keyupdate
            if self.phase != CONNECTED:
                return {"out": "unexpected"}
            self.epoch = (self.epoch + 1) & 0xFFFF
            return {"out": "key_updated"}
        if mtype == 32:  # close
            self.phase = CLOSED
            return {"out": "closed"}
        return {"out": "unknown_message"}


@register_target("toyfields")
class ToyFieldsTarget:
    """PaperTarget adapter over the in-process ToyFields server.

    Restore mode is ``snapshot``: the state reached at q is deep-copied and
    each probe works on a fresh copy.  This is the Python in-memory
    equivalent of the paper's process snapshot (and is all Windows can do;
    the real C adapters use fork/replay).
    """

    name = "toyfields"
    protocol = "toyfields"
    role = "server"
    cell = "toyfields"

    def __init__(self, key: int = 0xA5):
        self.key = key & 0xFF
        self._states: dict[str, dict] = {}
        self._models = {a: message_model(a) for a in ALPHAS}
        self.representatives = {}
        self.run_id = 0
        self._capture_states()

    # -- state capture ---------------------------------------------------
    def _fresh(self) -> ToyFieldsServer:
        return ToyFieldsServer(self.key)

    def _send(self, server: ToyFieldsServer, logical: bytes) -> dict:
        self.run_id += 1
        return server.handle_wire(seal(logical, self.key))

    def _capture_states(self) -> None:
        accesses = self.q0_accesses()
        for q in accesses:
            server = self._fresh()
            for name in accesses[q]:
                logical = self._models[name].base
                self._send(server, logical)
            self._states[q] = copy.deepcopy(server.state())

    def q0_accesses(self):
        return {
            "q0": (),
            "q1": ("clienthello",),
            "q2": ("clienthello", "finished"),
            "q3": ("clienthello", "finished", "close"),
        }

    def sigma0(self):
        return list(ALPHAS)

    def message_model(self, alpha: str) -> MessageSpec:
        return self._models[alpha]

    def baseline(self, q: str, alpha: str) -> bytes:
        return self._models[alpha].base

    def sigma_pre(self, q: str) -> str:
        return snapshot_hex(self._states[q])

    def restore_mode(self) -> str:
        return "snapshot"

    def state_variables(self):
        return ["phase", "authenticated"]

    # -- probe -----------------------------------------------------------
    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        state = copy.deepcopy(self._states[q])
        server = ToyFieldsServer(self.key)
        server.phase = state["phase"]
        server.authenticated = state["authenticated"]
        server.epoch = state["epoch"]
        out = self._send(server, mutation.plaintext)
        return ProbeObservation(
            out=str(out.get("out")), err=out.get("err"),
            sigma=snapshot_hex(server.state()),
            raw_var=raw_snapshot_hex(server.state()),
            sent=None, restore_mode="snapshot", run_id=self.run_id)

    # -- representative registration ------------------------------------
    def register_representative(self, symbol) -> None:
        self.representatives[symbol.name] = symbol

    def logical_for(self, symbol_name: str) -> bytes:
        """Logical wire for a base or representative symbol name."""
        if symbol_name in self._models:
            return self._models[symbol_name].base
        sym = self.representatives[symbol_name]
        model = self._models[sym.alpha]
        return model.with_override(sym.field, sym.representative)

    def learning_symbols(self, names) -> dict[str, bytes]:
        return {n: self.logical_for(n) for n in names}

    def learning_sul(self, names):
        """A fresh-session SUL over the given alphabet names."""
        return ToyFieldsSul(self.learning_symbols(names))


class ToyFieldsHarness:
    """SessionHarness for the §5.1 happy-flow + write-back verification."""

    def __init__(self, key: int = 0xA5):
        self.key = key & 0xFF
        self.reset()

    def reset(self):
        self.server = ToyFieldsServer(self.key)

    def state(self):
        return self.server.state()

    def step(self, symbol: str) -> dict:
        obs = self.server.handle_wire(seal(base_wire(symbol), self.key))
        return {"out": str(obs.get("out")), "err": obs.get("err"),
                "state": self.server.state()}

    def set_state(self, name: str, value) -> bool:
        if name not in ("phase", "authenticated", "epoch"):
            return False
        setattr(self.server, name, value)
        return True


class ToyFieldsSul:
    """Duck-typed SUL for MealyLearner over ToyFields messages."""

    def __init__(self, symbols: dict[str, bytes], key: int = 0xA5):
        self.symbols = dict(symbols)
        self.key = key & 0xFF
        self.runs = 0

    def _dispatch(self, server: ToyFieldsServer, name: str) -> dict:
        self.runs += 1
        obs = server.handle_wire(seal(self.symbols[name], self.key))
        return {"out": str(obs.get("out")), "err": obs.get("err"),
                "var": snapshot_hex(server.state())}

    def run_sequence(self, seq):
        server = ToyFieldsServer(self.key)
        return [self._dispatch(server, name) for name in seq]

    def initial_sigma(self):
        return snapshot_hex(ToyFieldsServer(self.key).state())

    def symbol_fingerprint(self, symbol, prefix=None):
        server = ToyFieldsServer(self.key)
        for name in (prefix or ()):
            self._dispatch(server, name)
        obs = self._dispatch(server, symbol)
        key = (f"out:{obs['out']}",)
        return key, key
