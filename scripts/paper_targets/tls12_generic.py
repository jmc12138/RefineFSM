"""Generic TLS 1.2 PaperTarget over a v3 harness (LAYOUT/VAR/SET).

Targets supply:

- a `CVarSul` subclass with the target's real-key teacher and a v3
  harness binary that prints a one-shot `LAYOUT` line;
- the symbol table (after any ClientHello template swap);
- the name of the projection regions (the semantic V_state axes);
- Q0/Σ0.

The raw v3 VAR dump contains random/key/IV bytes; `LayoutTls12Sul`
projects it in `_outcome`, so learner cells are deterministic.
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

from refinefsm.paper.adapters import ProbeObservation  # noqa: E402
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa
from learn_wolfssl_var import CVarSul  # noqa: E402
from learn_wolfssl_hs_full import _DynSymbols  # noqa: E402
from wolfssl import _PaperSymbols, _tls_fields  # noqa: E402
from tls_labels import annotate_alert  # noqa: E402


class LayoutTls12Sul(CVarSul):
    """CVarSul + LAYOUT capture + projected VAR in observations."""

    layout = None
    projects_var = True
    last_raw_var = None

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
                layout, order = {}, []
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

    def _outcome(self, fields):
        sent = fields.get("sent") if fields else None
        obs = super()._outcome(fields)
        if isinstance(obs, dict):
            if "var" in obs:
                self.last_raw_var = obs["var"]
                obs["var"] = project_regions(self, obs["var"])
            if sent:
                obs["out"] = annotate_alert(str(obs.get("out")), sent)
        return obs

    def set_state(self, name, value) -> bool:
        """Write one projected V_state region back (v3 harness SET).

        ``name`` is a LAYOUT region; the harness SET takes the absolute
        byte offset in the raw VAR dump.  A rejected SET still answers END
        with ERR PROTOCOL in ``err_extra``, so that case returns False.
        """
        layout = self.layout or {}
        loc = (layout.get("regions") or {}).get(name)
        if loc is None:
            return False
        off, length = loc
        try:
            raw = int(value).to_bytes(length, "big")
        except (OverflowError, ValueError):
            return False
        self._send(b"SET " + str(off).encode() + b" " + raw.hex().encode())
        block = self._read_block(self._budget_seconds + 10)
        if block is None:
            return False
        fields, _pcs = block
        return "err_extra" not in (fields or {})


def project_regions(sul, var_hex, regions=None):
    if not var_hex or var_hex == "-":
        return ""
    layout = getattr(sul, "layout", None)
    if not layout:
        return var_hex
    names = regions if regions is not None else getattr(
        sul, "sigma_regions", ())
    out = []
    for name in names:
        loc = layout["regions"].get(name)
        if loc is None:
            continue
        off, ln = loc
        out.append(var_hex[2 * off:2 * (off + ln)])
    return "".join(out) if out else var_hex


class Tls12PaperTarget:
    protocol = "tls12"
    role = "server"

    def restore_mode(self):
        return "replay"

    def __init__(self, sul, symbols, *, name, cell, sigma0, q0,
                 sigma_regions, dynamic_names) -> None:
        self.sul = sul
        self.symbols = symbols
        self.name = name
        self.cell = cell
        self._sigma0 = list(sigma0)
        self._q0 = dict(q0)
        self._dynamic = set(dynamic_names)
        self.sigma_regions = tuple(sigma_regions)
        self.reps = {}
        self.sul.sigma_regions = self.sigma_regions
        self.sul.initial_sigma = self._initial_sigma

    # -- state ----------------------------------------------------------
    def q0_accesses(self):
        return dict(self._q0)

    def sigma0(self):
        return list(self._sigma0)

    def state_variables(self):
        return list(self.sigma_regions)

    def _project(self, obs):
        if not isinstance(obs, dict):
            return ""
        if getattr(self.sul, "projects_var", False):
            return str(obs.get("var") or "")
        return project_regions(self.sul, obs.get("var"),
                               self.sigma_regions)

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

    # -- messages -------------------------------------------------------
    def message_model(self, alpha: str) -> MessageSpec:
        wire = self.symbols[alpha]
        if isinstance(wire, str):
            wire = bytes.fromhex(wire)
        return MessageSpec(alpha, wire, tuple(_tls_fields(wire)))

    def baseline(self, q: str, alpha: str) -> bytes:
        if alpha not in self._dynamic:
            wire = self.symbols[alpha]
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
        return {}
