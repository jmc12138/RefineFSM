"""GnuTLS 3.8.9 PaperTarget adapter.

Reuses the staging `gnutls_profile.CGnutlsVarSul` (real TLS 1.2 teacher +
GnuTLS transport/VAR) and the GnuTLS v3 harness.  Projection keeps the
paper's GnuTLS axes (handshake_state, handshake_final_state,
initial_negotiation_completed); sent TLS alerts are annotated.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_GNUTLS = os.environ.get(
    "GNUTLS_DIR",
    os.path.join(_ROOT, "artifacts", "2026-11-07-refinefsm-full-targets",
                 "gnutls"))
for _p in (os.path.join(_ROOT, "src"), os.path.join(_ROOT, "scripts"),
           _HERE, _GNUTLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gnutls_profile as gp  # noqa: E402
import learn_wolfssl_hs_full as hf  # noqa: E402
from tls_labels import annotate_alert  # noqa: E402
from tls12_generic import Tls12PaperTarget  # noqa: E402

SIG_REGIONS = (
    "internals.handshake_state",
    "internals.handshake_final_state",
    "internals.initial_negotiation_completed",
)


def project_layout(layout: dict, var_hex: str, names) -> str:
    if not var_hex or var_hex == "-":
        return ""
    if not layout:
        return var_hex
    out = []
    for name in names:
        loc = layout.get(name)
        if loc is None:
            continue
        off, ln = loc
        out.append(var_hex[2 * off:2 * (off + ln)])
    return "".join(out) if out else var_hex


class PaperGnutlsSul(gp.CGnutlsVarSul):
    sigma_regions = SIG_REGIONS
    projects_var = True
    last_raw_var = None

    def _outcome(self, fields):
        sent = fields.get("sent") if fields else None
        obs = super()._outcome(fields)
        if isinstance(obs, dict) and "var" in obs:
            self.last_raw_var = obs["var"]
            obs["var"] = project_layout(self._layout, obs["var"],
                                        self.sigma_regions)
            if sent:
                obs["out"] = annotate_alert(str(obs.get("out")), sent)
        return obs


def build_target(binary: str, cert: str, key: str,
                 **kwargs) -> Tls12PaperTarget:
    # Normalize the OpenSSL-style ClientHello record version (same reason
    # as the OpenSSL cell: a 0x0301 record makes the version gate answer
    # before the record-type/handshake-type gate).
    ch = bytearray(hf.SYMBOLS["clienthello"])
    if len(ch) >= 3 and ch[0] == 0x16:
        ch[1:3] = b"\x03\x03"
    hf.SYMBOLS["clienthello"] = bytes(ch)
    sul = PaperGnutlsSul(binary, cert, key, full_mode="sequence")
    return Tls12PaperTarget(
        sul, gp.SYMBOLS, name="gnutls", cell="gnutls-3.8.9-tls12",
        sigma0=["clienthello", "cke", "ccs", "finished_enc",
                "appdata_enc", "certificate", "hello_request",
                "alert_close"],
        q0={"q0": (), "q1": ("clienthello",),
            "q2": ("clienthello", "cke")},
        sigma_regions=SIG_REGIONS,
        dynamic_names=hf.DYNAMIC, **kwargs)
