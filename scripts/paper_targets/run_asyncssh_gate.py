"""Run the paper-method campaign on the AsyncSSH 2.20.0 SSH cell.

On H200:
  ASYNCSSH_DIR=/asyncssh python3 -u scripts/paper_targets/run_asyncssh_gate.py \
      --binary /asyncssh/harness_asyncssh_stage.py \
      --out artifacts/2026-11-11-paper-v3/asyncssh-ssh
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
    d = os.environ.get(
        "ASYNCSSH_DIR",
        os.path.join(_ROOT, "artifacts", "2026-11-07-refinefsm-full-targets",
                     "asyncssh"))
    ap.add_argument("--asyncssh-dir", default=d)
    ap.add_argument("--binary", default=None)
    ap.add_argument("--host-key", default=None)
    ap.add_argument("--host-public", default=None)
    ap.add_argument("--authorized-keys", default=None)
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "artifacts", "2026-11-11-paper-v3", "asyncssh-ssh"))
    ap.add_argument("--rules", default="")
    ap.add_argument("--max-runs", type=int, default=1_000_000)
    ap.add_argument("--max-rounds", type=int, default=16)
    ap.add_argument("--max-probes", type=int, default=64)
    ap.add_argument("--reference-depth", type=int, default=0)
    ap.add_argument("--max-symbols", type=int, default=12)
    ap.add_argument("--bounded-depth", type=int, default=0)
    args = ap.parse_args()
    os.environ["ASYNCSSH_DIR"] = args.asyncssh_dir
    base = args.asyncssh_dir
    args.binary = args.binary or os.path.join(
        base, "harness_asyncssh_stage.py")
    args.host_key = args.host_key or os.path.join(
        base, "keys", "asyncssh_ed25519_host_key")
    args.host_public = args.host_public or os.path.join(
        base, "keys", "asyncssh_ed25519_host_key.public")
    args.authorized_keys = args.authorized_keys or os.path.join(
        base, "keys", "authorized_keys")

    from refinefsm.paper.campaign import CampaignConfig, run_target
    from refinefsm.paper.compliance import RulePack
    from asyncssh_target import AsyncsshPaperTarget

    target = AsyncsshPaperTarget(
        args.binary, args.host_key, args.host_public, args.authorized_keys,
        sigma0=["KexInit", "KexEcdhInit", "NewKeys", "ServiceRequest",
                "UserAuthPublicKeyQuery", "UserAuthPublicKeySigned",
                "ChannelOpenSession", "UnknownMessage"])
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
        target="asyncssh", protocol="ssh", role="server",
        out_dir=args.out, rules=rules, max_runs=args.max_runs,
        max_rounds=args.max_rounds, conformance_depth=1,
        conformance_max_words=20, partition_max_probes=args.max_probes,
        solve_all_fields=False, max_symbols=args.max_symbols,
        n_random=1, n_multi=1,
        notes=("gate scope: q0..q3, 8-symbol happy-flow Sigma0, "
               "12-symbol cap; AsyncSSH 2.20.0 SSH (pure Python); profile "
               "mutant battery as Fuzz, op-family as field; LAYOUT-name "
               "projection"))
    result = run_target(target, config)
    print(json.dumps(result.to_dict(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
