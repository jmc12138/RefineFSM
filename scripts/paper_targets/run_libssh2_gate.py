"""Run the paper-method campaign on the libssh2 1.11.1 SSH-client cell.

On H200:
  LIBSSH2_TARGET_ROOT=/libssh2 LIBSSH2_DIR=/libssh2/integration \
  python3 scripts/paper_targets/run_libssh2_gate.py \
      --binary /libssh2/harness_libssh2_v3_normal \
      --out artifacts/2026-11-11-paper-v3/libssh2-ssh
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--libssh2-dir", default=os.environ.get(
        "LIBSSH2_DIR", "/libssh2/integration"))
    ap.add_argument("--binary", default=os.environ.get(
        "LIBSSH2_BINARY", "/libssh2/bin/harness_libssh2_v3_normal"))
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "libssh2-ssh"))
    ap.add_argument("--rules", default=os.path.join(
        _ROOT, "configs", "paper_rules", "ssh.json"))
    ap.add_argument("--max-runs", type=int, default=1_000_000)
    ap.add_argument("--max-rounds", type=int, default=16)
    ap.add_argument("--max-probes", type=int, default=64)
    ap.add_argument("--reference-depth", type=int, default=0)
    ap.add_argument("--max-symbols", type=int, default=24)
    ap.add_argument("--bounded-depth", type=int, default=0)
    args = ap.parse_args()
    os.environ["LIBSSH2_DIR"] = args.libssh2_dir
    root = os.path.dirname(args.libssh2_dir.rstrip("/\\")) or "/libssh2"
    os.environ.setdefault("LIBSSH2_TARGET_ROOT", root)

    from refinefsm.paper.campaign import CampaignConfig, run_target
    from refinefsm.paper.compliance import RulePack
    from libssh2_target import Libssh2PaperTarget

    q0 = {
        "q0": ((), "KexInit"),
        "q1": (("KexInit",), "KexEcdhReply"),
        "q2": (("KexInit", "KexEcdhReply"), "NewKeys"),
        "q3": (("KexInit", "KexEcdhReply", "NewKeys"), "ServiceAccept"),
        "q4": (("KexInit", "KexEcdhReply", "NewKeys"), "UnknownMessage"),
    }
    target = Libssh2PaperTarget(
        args.binary, q0=q0,
        sigma0=["KexInit", "KexEcdhReply", "NewKeys", "ServiceAccept",
                "UserAuthPkOk", "UserAuthSuccess",
                "ChannelOpenConfirmation", "UnknownMessage"])
    if getattr(args, "bounded_depth", 0) > 0:
        from bounded_run import run_bounded
        result = run_bounded(target, args.out, args.bounded_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    if getattr(args, "reference_depth", 0) > 0:
        from reference_run import run_reference
        result = run_reference(target, args.out,
                               args.reference_depth)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0
    rules = RulePack.load(args.rules) if args.rules else None
    config = CampaignConfig(
        target="libssh2", protocol="ssh", role="client",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds, conformance_depth=1,
        conformance_max_words=20, partition_max_probes=args.max_probes,
        solve_all_fields=False, max_symbols=args.max_symbols, n_random=1, n_multi=1,
        compliance_fields=(("UnknownMessage", "unknown"),),
        notes=("gate scope: q0..q4 (incl. UnknownMessage), 8-symbol "
               f"Sigma0, {args.max_symbols}-symbol cap; libssh2 1.11.1 SSH client; profile "
               "mutant battery as Fuzz, op-family as field; RFC 4253 11.4 "
               "unknown-message rule",))
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
