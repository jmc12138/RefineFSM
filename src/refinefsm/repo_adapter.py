"""RepoAdapter (doc 7.1): source version, build options, protocol entry and
executable-target management for one analysis target.

The adapter pins the target configuration (configs/target.yaml + per-target
yaml), verifies paths, loads the replay driver and input encoder and produces
the run manifest used by the report generator (doc 7.4: every run records
source version, build config, inputs, timeouts).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import yaml


@dataclass
class TargetConfig:
    """Everything the pipeline needs to know about one target."""

    name: str
    protocol: str
    implementation: str
    source_path: str
    entry_file: str
    entry_function: str
    scope_depth: int = 2
    commit: str = "unspecified"
    tag: str = ""
    driver_script: str = ""
    input_encoder: str = ""  # "function" name inside driver_script
    input_field_vars: Dict[str, str] = field(default_factory=dict)  # local var -> input field
    phase_anchors: Dict[str, List[str]] = field(default_factory=dict)  # phase -> handler functions
    phases: List[str] = field(default_factory=list)  # protocol phase values (model states)
    initial_phase: str = "START"
    event_map: List[Dict[str, Any]] = field(default_factory=list)
    event_map_outputs: List[Dict[str, Any]] = field(default_factory=list)
    replay_timeout_s: float = 10.0
    observable_keys: List[str] = field(default_factory=lambda: ["out", "error_code"])
    max_iterations: int = 5
    max_depth: int = 8
    build_config: Dict[str, Any] = field(default_factory=dict)
    llm: Dict[str, Any] = field(default_factory=dict)
    # triage vocabulary (target-specific, was hardcoded in the classifier):
    # phase_var, reject_outputs, emitter_prefixes
    triage: Dict[str, Any] = field(default_factory=dict)
    # ablation switches for the experiment matrix (doc 9.4): refinement,
    # audit, escalation, probes - absent = enabled
    ablation: Dict[str, Any] = field(default_factory=dict)
    # self.X attributes that are resource handles / transport plumbing, not
    # protocol state (variables.exclude): they are written in __init__ of an
    # adapter harness and must not become model variables
    variable_excludes: List[str] = field(default_factory=list)
    # config-declared model variables (backlog 3.1): dotted persistent
    # attributes (``self.sock.version``) are READ in guard conditions but
    # never written by a recognized ``self.X = literal`` store, so there is
    # no writes-site to derive them from - variables.declare names them
    # explicitly ({type, initial, domain}, same shape as derived decls)
    variable_decls: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # vendored-source audit anchors (backlog 2.4): rules attaching the REAL
    # implementation's own source slices to the audit context, matched on the
    # observed output. Each rule: {match_outputs: [...], anchors:
    # [{file (config-relative), function ("Class.method" or "func"), why}]}.
    # For adapter targets the single-file index never reaches the vendored
    # package, so without anchors the audit is RFC-vs-adapter only.
    audit_anchors: List[Dict[str, Any]] = field(default_factory=list)
    base_dir: str = ""
    entry_file_rel: str = ""  # canonical config-relative path (identity, not IO)

    @staticmethod
    def from_yaml(path: str) -> "TargetConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        base = os.path.dirname(os.path.abspath(path))
        src = raw.get("source", {})
        drv = raw.get("driver", {})
        entry_file = os.path.normpath(
            os.path.join(base, src["entry_file"])) if not os.path.isabs(src["entry_file"]) else src["entry_file"]
        # identity-bearing paths are config-relative POSIX: the same commit
        # must hash identically on any host or container (doc 10)
        entry_file_rel = os.path.relpath(entry_file, base).replace(os.sep, "/")
        cfg = TargetConfig(
            name=raw["name"],
            protocol=raw["protocol"],
            implementation=raw["implementation"],
            source_path=raw.get("source_path", base),
            entry_file=entry_file,
            entry_file_rel=entry_file_rel,
            entry_function=src["entry_function"],
            scope_depth=int(src.get("scope_depth", 2)),
            commit=raw.get("version", {}).get("commit", "unspecified"),
            tag=raw.get("version", {}).get("tag", ""),
            driver_script=os.path.join(base, drv["script"]) if drv.get("script") else "",
            input_encoder=drv.get("input_encoder", ""),
            input_field_vars=src.get("input_field_vars", {}),
            phase_anchors=raw.get("phase_anchors", {}),
            phases=list(raw.get("phases", [])),
            initial_phase=raw.get("initial_phase", "START"),
            event_map=raw.get("events", []),
            event_map_outputs=raw.get("outputs", []),
            replay_timeout_s=float(raw.get("replay", {}).get("timeout_s", 10.0)),
            observable_keys=list(raw.get("replay", {}).get(
                "observable_keys", ["out", "error_code"])),
            max_iterations=int(raw.get("analysis", {}).get("max_iterations", 5)),
            max_depth=int(raw.get("analysis", {}).get("max_depth", 8)),
            build_config=raw.get("build", {}),
            llm=raw.get("llm", {}),
            triage=_validated_triage(raw.get("triage", {})),
            ablation=raw.get("ablation", {}),
            variable_excludes=_validated_excludes(raw.get("variables", {})),
            variable_decls=_validated_decls(raw.get("variables", {})),
            audit_anchors=list(raw.get("audit_anchors", []) or []),
            base_dir=base,
        )
        return cfg


def _validated_excludes(variables: Dict[str, Any]) -> List[str]:
    """variables.exclude must be a list of strings - same degradation logic
    as the triage vocabulary: a scalar would become per-character matching
    and silently exclude nothing (or everything), so fail at config load."""
    excl = (variables or {}).get("exclude", []) or []
    if not isinstance(excl, list) or not all(isinstance(x, str) for x in excl):
        raise ValueError(f"variables.exclude must be a list of strings, got: {excl!r}")
    return list(excl)


def _validated_decls(variables: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """variables.declare (backlog 3.1) names model variables the index cannot
    derive - dotted persistent attributes have no recognized ``self.X =
    literal`` write site. Each declaration needs the full {type, initial,
    domain} shape (same as derived declarations); fail at config load rather
    than half-lifting guards against an undeclared name."""
    decls = (variables or {}).get("declare", {}) or {}
    if not isinstance(decls, dict):
        raise ValueError(f"variables.declare must be a mapping, got: {decls!r}")
    for name, decl in decls.items():
        if not isinstance(decl, dict) or not {"type", "initial", "domain"} <= set(decl):
            raise ValueError(
                f"variables.declare[{name!r}] must map to "
                f"{{type, initial, domain}}, got: {decl!r}")
    return {k: dict(v) for k, v in decls.items()}


def _validated_triage(triage: Dict[str, Any]) -> Dict[str, Any]:
    """Reject vocabulary shapes that would silently degrade downstream: a YAML
    scalar fed to set()/tuple() becomes per-character matching (every letter
    an emitter prefix; no output ever in the reject class) with no warning —
    results would be quietly wrong, so fail at config load instead."""
    list_keys = ("reject_outputs", "emitter_prefixes")
    for key in list_keys:
        if key not in triage:
            continue
        v = triage[key]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ValueError(
                f"triage.{key} must be a list of strings, got: {v!r}")
    pv = triage.get("phase_var")
    if pv is not None and not isinstance(pv, str):
        raise ValueError(f"triage.phase_var must be a string, got: {pv!r}")
    return triage


class RepoAdapter:
    """Manages the pinned target: paths, provenance, driver and encoder."""

    def __init__(self, config: TargetConfig) -> None:
        self.config = config
        self._encoder: Optional[Callable[..., List[bytes]]] = None

    def verify(self) -> List[str]:
        """Check the pinned files exist; returns a list of problems."""
        problems = []
        if not os.path.isfile(self.config.entry_file):
            problems.append(f"entry file missing: {self.config.entry_file}")
        if self.config.driver_script and not os.path.isfile(self.config.driver_script):
            problems.append(f"driver script missing: {self.config.driver_script}")
        return problems

    def manifest(self) -> Dict[str, Any]:
        return {
            "target": self.config.name,
            "protocol": self.config.protocol,
            "implementation": self.config.implementation,
            "source_version": {"commit": self.config.commit, "tag": self.config.tag},
            "entry": {"file": self.config.entry_file, "function": self.config.entry_function},
            "build_config": self.config.build_config,
            "interpreter": sys.version,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        }

    # -- replay plumbing ------------------------------------------------------

    def encoder(self) -> Callable[..., List[bytes]]:
        """Load ``input_encoder`` from the driver script (target-specific
        mapping from abstract events to concrete wire bytes)."""
        if self._encoder is not None:
            return self._encoder
        if not self.config.driver_script or not self.config.input_encoder:
            raise RuntimeError("target config has no driver.input_encoder for replay")
        spec = importlib.util.spec_from_file_location("_refinefsm_target_driver", self.config.driver_script)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load driver module: {self.config.driver_script}")
        module = importlib.util.module_from_spec(spec)
        # load in isolation; driver modules are trusted project files
        spec.loader.exec_module(module)
        fn = getattr(module, self.config.input_encoder)
        self._encoder = fn
        return fn
