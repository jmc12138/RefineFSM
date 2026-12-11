"""Command-line entry: run the pipeline on a target config (doc section 14)."""

from __future__ import annotations

import argparse
import os
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="refinefsm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run the analysis pipeline on a target")
    p_run.add_argument("--config", required=True, help="path to target yaml")
    p_run.add_argument("--properties", required=True, help="path to properties yaml")
    p_run.add_argument("--out", default="experiments", help="output root directory")
    p_run.add_argument("--strict", action="store_true",
                       help="exit non-zero when the run ends with unresolved records")

    p_demo = sub.add_parser("demo", help="end-to-end vertical slice on the demo target")
    p_demo.add_argument("--out", default=os.path.join("experiments"), help="output root directory")
    p_demo.add_argument("--strict", action="store_true",
                        help="exit non-zero when the run ends with unresolved records")

    args = parser.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    project = os.path.dirname(os.path.dirname(here))  # src/.. = project root
    sys.path.insert(0, os.path.join(project, "src"))

    from .pipeline import Pipeline

    if args.cmd == "run":
        target_yaml = args.config
        properties_yaml = args.properties
    else:
        target_yaml = os.path.join(project, "configs", "target.yaml")
        properties_yaml = os.path.join(project, "configs", "properties.yaml")

    result = Pipeline(target_yaml, properties_yaml, args.out).run()
    stats = result.stats
    print(f"run: {result.run_id}")
    print(f"out: {result.run_dir}")
    print(
        f"triage: {stats['triage']} | defects: {stats['confirmed_defects']} | "
        f"audit findings: {stats['audit_findings']} | unresolved: {len(result.unresolved)}"
    )
    if args.strict and result.unresolved:
        print(f"strict mode: {len(result.unresolved)} unresolved record(s); failing",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
