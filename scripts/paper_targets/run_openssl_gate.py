"""Run the paper-method campaign on the OpenSSL dev TLS 1.2 cell.

Usage inside refinefsm-docker:
    python3 scripts/paper_targets/run_openssl_gate.py \
        --out artifacts/2026-11-11-paper-v3/openssl-tls12
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
sys.path.insert(0, _HERE)

import learn_wolfssl as W  # noqa: E402
import learn_wolfssl_hs_full as F  # noqa: E402
from learn_openssl_hs import SYMBOLS as HS_SYMBOLS  # noqa: E402
from refinefsm.paper.campaign import CampaignConfig, run_target  # noqa: E402
from refinefsm.paper.compliance import RulePack  # noqa: E402
from tls12_generic import LayoutTls12Sul, Tls12PaperTarget  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary",
                    default="/root/c-work/harness_openssl_v3")
    ap.add_argument("--cert", default=(
        "/root/c-work/wolfssl-5.9.4-stable/certs/server-cert.pem"))
    ap.add_argument("--key", default=(
        "/root/c-work/wolfssl-5.9.4-stable/certs/server-key.pem"))
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "openssl-tls12"))
    ap.add_argument("--rules", default=os.path.join(
        _ROOT, "configs", "paper_rules", "tls12.json"))
    ap.add_argument("--max-runs", type=int, default=2_000_000)
    ap.add_argument("--max-rounds", type=int, default=32)
    ap.add_argument("--max-probes", type=int, default=128)
    ap.add_argument("--reference-depth", type=int, default=0)
    args = ap.parse_args()

    # The OpenSSL server needs the OpenSSL ClientHello template; swap it
    # BEFORE the teacher/session resolves any symbol.  Normalize the
    # record-layer version to 0x0303: the 0x0301 template makes the
    # server's version gate answer protocol_version before the record-type
    # gate, which would misattribute a version rejection to the type rule.
    ch = bytearray(HS_SYMBOLS["clienthello"])
    if len(ch) >= 3 and ch[0] == 0x16:
        ch[1:3] = b"\x03\x03"
    F.SYMBOLS["clienthello"] = bytes(ch)
    W.ERR_NAMES.update({1: "ssl_error_ssl", 3: "ssl_want_write",
                        5: "syscall_error"})
    sul = LayoutTls12Sul(args.binary, args.cert, args.key,
                         full_mode="sequence")
    target = Tls12PaperTarget(
        sul, F.SYMBOLS, name="openssl-dev", cell="openssl-dev-tls12",
        sigma0=["clienthello", "cke", "ccs", "finished_enc",
                "appdata_enc", "certificate", "hello_request",
                "alert_close"],
        q0={"q0": (), "q1": ("clienthello",),
            "q2": ("clienthello", "cke")},
        sigma_regions=("statem.state", "statem.hand_state",
                       "statem.in_init", "s3.change_cipher_spec",
                       "s3.tmp.cert_req"),
        dynamic_names=F.DYNAMIC)
    if getattr(args, "reference_depth", 0) > 0:
        from reference_run import run_reference
        result = run_reference(target, args.out,
                               args.reference_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    rules = RulePack.load(args.rules)
    config = CampaignConfig(
        target="openssl-dev", protocol="tls12", role="server",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds, conformance_depth=2,
        conformance_max_words=500, partition_max_probes=args.max_probes,
        solve_all_fields=False,
        compliance_fields=(("clienthello", "record_type"),
                           ("clienthello", "handshake_type"),
                           ("ccs", "record_type")),
        n_random=1, n_multi=1,
        notes=("gate scope: q0/q1/q2, 8-symbol Sigma0; "
               "OpenSSL dev cc7357b2 TLS1.2",))
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
