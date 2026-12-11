"""s2n-tls 1.5.14 PaperTarget adapter.

Reuses the staging `learn_s2n_full.CVarS2NSul` (real TLS 1.2 teacher) and
the s2n v3 harness.  The s2n SUL already parses LAYOUT and VAR; this
adapter projects the raw VAR onto the paper's semantic axes
(handshake_type, message_number, state_machine, end_of_messages) and
annotates sent TLS alerts.  S2N_DIR points at the staging directory
(`/s2n` on H200 or artifacts/.../s2n locally).
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_S2N = os.environ.get(
    "S2N_DIR",
    os.path.join(_ROOT, "artifacts", "2026-11-07-refinefsm-full-targets",
                 "s2n"))
for _p in (os.path.join(_ROOT, "src"), os.path.join(_ROOT, "scripts"),
           _HERE, _S2N):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import learn_s2n_full as s2nf  # noqa: E402
import learn_wolfssl_hs_full as hf  # noqa: E402
from learn_s2n_full import CVarS2NSul  # noqa: E402
from tls_labels import annotate_alert  # noqa: E402
from tls12_generic import Tls12PaperTarget  # noqa: E402

SIG_REGIONS = (
    "handshake.handshake_type",
    "handshake.message_number",
    "handshake.state_machine",
    "handshake.end_of_messages",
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


class PaperS2NSul(CVarS2NSul):
    sigma_regions = SIG_REGIONS
    projects_var = True
    last_raw_var = None

    def _outcome(self, fields):
        sent = fields.get("sent") if fields else None
        obs = super()._outcome(fields)
        if isinstance(obs, dict) and "var" in obs:
            self.last_raw_var = obs["var"]
            obs["var"] = project_layout(self.layout, obs["var"],
                                        self.sigma_regions)
            if sent:
                obs["out"] = annotate_alert(str(obs.get("out")), sent)
        return obs


def build_target(binary: str, cert: str, key: str,
                 **kwargs) -> Tls12PaperTarget:
    s2nf.install_alphabet()
    sul = PaperS2NSul(binary, cert, key, full_mode="sequence")
    return Tls12PaperTarget(
        sul, hf.SYMBOLS, name="s2n", cell="s2n-1.5.14-tls12",
        sigma0=["clienthello", "cke", "ccs", "finished_enc",
                "appdata_enc", "certificate", "hello_request",
                "alert_close"],
        q0={"q0": (), "q1": ("clienthello",),
            "q2": ("clienthello", "cke")},
        sigma_regions=SIG_REGIONS,
        dynamic_names=hf.DYNAMIC, **kwargs)
