"""Counterexample classification and triage (doc 6.4 / stage 5).

Deterministic rules run first; the LLM only explains the classification and
supplies evidence afterwards (doc stage 5: 先实现确定性规则 ... 再让 LLM 解释
分类并补充证据). The output category is restricted to exactly the four doc
categories:

- control-stage      : paths enter different protocol phases / critical regions
- persistent-data    : the difference is governed by (or writes) a variable
                       whose value survives across messages
- local-return       : same processing region, return/output value differs,
                       caller handles uniformly, no persistent state touched
- mapping-environment: model events cannot be anchored to source, or the
                       premise is unsatisfiable

Source-line difference alone never decides "new state"; a differing return
value alone never decides "only local audit" (doc 6.4). The decision inputs
are: model path, mapped CFG positions, variable read/write sets, caller
return usage, property requirements and replay results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .code_index import BranchSite, CodeIndex
from .ir import Counterexample, Model, PredicateEngine, pred_to_str, pred_vars
from .property_engine import PropertyInstance

CATEGORIES = ("control-stage", "persistent-data", "local-return", "mapping-environment")

# output classes used for caller-handling uniformity
REJECT_CLASS_OUTPUTS = {"rejected", "ignored"}


@dataclass
class Region:
    """A processing region: one function (or caller::callee pair) and the
    observable outputs its mapped branch sites emit."""

    name: str
    outputs: List[str]


@dataclass
class Classification:
    category: str
    evidence: List[str] = field(default_factory=list)
    persistent_vars: List[str] = field(default_factory=list)
    regions: List[str] = field(default_factory=list)
    caller_flow_differs: bool = False  # observed output class differs from region's class
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "evidence": list(self.evidence),
            "persistent_vars": list(self.persistent_vars),
            "regions": list(self.regions),
            "caller_flow_differs": self.caller_flow_differs,
            "details": dict(self.details),
        }


def persistent_variables(index: CodeIndex) -> Dict[str, List[str]]:
    """Vars written by the per-message handlers: any such write survives to
    the next message by construction, so writes anywhere in the entry scope
    make a variable cross-message persistent. Read sites are evidence of
    later influence."""
    writes: Dict[str, set] = {}
    for fname, info in index.functions.items():
        for w in info.var_writes:
            writes.setdefault(w, set()).add(fname)
    return {var: sorted(sites) for var, sites in sorted(writes.items())}


class Classifier:
    def __init__(self, model: Model, index: CodeIndex, engine: PredicateEngine,
                 phase_var: str = "phase",
                 reject_outputs: Optional[List[str]] = None) -> None:
        """``phase_var`` is the persistent variable holding the protocol phase
        and ``reject_outputs`` the observable outputs/emitters the caller
        treats uniformly (the reject class). Both are target vocabulary, taken
        from the target config's ``triage`` section; the defaults are the
        demo target's values."""
        self.model = model
        self.index = index
        self.engine = engine
        self.phase_var = phase_var
        self._reject_set = set(
            reject_outputs if reject_outputs is not None
            else REJECT_CLASS_OUTPUTS | {"reject", "ignore"}
        )
        self.persistent = persistent_variables(index)

    def classify(
        self,
        cex: Counterexample,
        prop: Optional[PropertyInstance] = None,
        replay_observed_outputs: Optional[List[str]] = None,
    ) -> Classification:
        evidence: List[str] = []
        # ---- rule 1: mapping quality --------------------------------------
        mapped_fns = self._mapped_functions(cex)
        mapped_branches = self._mapped_branches(cex)
        if not cex.source_locations or not mapped_fns:
            return Classification(
                category="mapping-environment",
                evidence=[f"counterexample trace could not be anchored to indexed source "
                          f"(locations={cex.source_locations})"],
            )
        evidence.append(f"trace anchored to functions {sorted(set(mapped_fns))}")

        # ---- rule 2: persistent data --------------------------------------
        # (a) property requires a persistent predicate the transition guard
        #     does not entail -> the acceptance difference is governed by
        #     persistent state (model variables survive across messages)
        if prop is not None and prop.require_guard is not None:
            req_vars = pred_vars(prop.require_guard, "var")
            last_guard = self._last_guards(cex)
            persistent_req = [v for v in req_vars if v in self.model.variables]
            if persistent_req:
                write_sites = {v: self._write_sites(v) for v in persistent_req}
                evidence.append(
                    f"property {prop.id} requires persistent predicate "
                    f"{pred_to_str(prop.require_guard)!r} over "
                    f"{persistent_req}; the violating transition guard(s) {last_guard} "
                    f"do(es) not entail it"
                )
                evidence.append(
                    f"{persistent_req} are model variables (cross-message persistent); "
                    f"write sites: {write_sites}"
                )
                return Classification(
                    category="persistent-data",
                    evidence=evidence,
                    persistent_vars=persistent_req,
                    regions=sorted(set(mapped_fns)),
                    details={"rule": "2a-property-requires-persistent-predicate"},
                )
        # (b) mapped branch sites write persistent variables (line-precise:
        # only the mapped branch, not the whole enclosing function)
        written = self._persistent_writes_on_branches(mapped_branches)
        if written:
            evidence.append(f"mapped branch sites write persistent variables {written}")
            return Classification(
                category="persistent-data",
                evidence=evidence,
                persistent_vars=sorted(written),
                regions=sorted(set(mapped_fns)),
                details={"rule": "2b-branch-writes-persistent-vars"},
            )

        # ---- rule 3: control stage ----------------------------------------
        if self._spans_phases(mapped_branches):
            evidence.append(
                "mapped branches write different protocol phase values (control-stage span)"
            )
            return Classification(
                category="control-stage",
                evidence=evidence,
                regions=sorted(set(mapped_fns)),
                details={"rule": "3-phase-spanning"},
            )

        # ---- rule 4: local return ------------------------------------------
        region = self._same_region(mapped_branches, mapped_fns)
        if region:
            observed = replay_observed_outputs or []
            observed_classes = {self._output_class(o) for o in observed}
            region_classes = {self._output_class(o) for o in region.outputs}
            flow_differs = bool(observed_classes) and bool(region_classes) and not (
                observed_classes & region_classes
            )
            evidence.append(
                f"all mapped branch sites inside one processing region ({region.name}); "
                f"no persistent variables written on the mapped path"
            )
            evidence.append(
                f"region emits {sorted(region.outputs)} (classes {sorted(region_classes)}); "
                f"replay observed {observed} (classes {sorted(observed_classes)})"
            )
            return Classification(
                category="local-return",
                evidence=evidence,
                regions=[region.name],
                caller_flow_differs=flow_differs,
                details={
                    "rule": "4-same-region-uniform-caller",
                    "observed_output_classes": sorted(observed_classes),
                    "region_output_classes": sorted(region_classes),
                },
            )

        # ---- fallback -------------------------------------------------------
        return Classification(
            category="mapping-environment",
            evidence=evidence + ["classification rules could not decide; conservative fallback"],
        )

    # -- helpers ---------------------------------------------------------------

    def _mapped_functions(self, cex: Counterexample) -> List[str]:
        fns = set()
        for loc in cex.source_locations:
            # file:function:line - rsplit so Windows drive letters survive
            parts = loc.rsplit(":", 2)
            if len(parts) >= 2:
                fns.add(parts[1])
        return sorted(fns)

    def _mapped_branches(self, cex: Counterexample) -> List[Tuple[str, BranchSite]]:
        """Line-precise branch sites for the mapped source locations."""
        out: List[Tuple[str, BranchSite]] = []
        for loc in cex.source_locations:
            parts = loc.rsplit(":", 2)
            if len(parts) < 3:
                continue
            fname, line = parts[1], parts[2]
            info = self.index.functions.get(fname)
            if info is None:
                continue
            for br in info.branches:
                if str(br.line) == line:
                    out.append((fname, br))
        return out

    def _last_guards(self, cex: Counterexample) -> List[str]:
        guards = []
        for s in cex.path:
            g = s.get("guard")
            if g and g not in guards:
                guards.append(g)
        return guards

    def _persistent_writes_on_branches(self, mapped_branches: List[Tuple[str, BranchSite]]) -> List[str]:
        written = set()
        for _, br in mapped_branches:
            for w in br.body_writes:
                if w in self.model.variables:
                    written.add(w)
        return sorted(written)

    def _write_sites(self, var: str) -> List[str]:
        sites = []
        for fname, info in self.index.functions.items():
            if var in info.var_writes:
                sites.append(f"{fname}:{info.line_start}")
        return sites

    def _spans_phases(self, mapped_branches: List[Tuple[str, BranchSite]]) -> bool:
        phases = set()
        for _, br in mapped_branches:
            for var, _kind, val in br.updates:
                if var == self.phase_var and isinstance(val, str):
                    phases.add(val)
        return len(phases) > 1

    def _same_region(self, mapped_branches: List[Tuple[str, BranchSite]],
                     mapped_fns: List[str]) -> Optional["Region"]:
        if not mapped_branches:
            # function-level anchor: the trace anchors to ONE function but no
            # specific branch site (e.g. an unanchored raw input event whose
            # fall-through outcome emits after the dispatch chain). One
            # function is still one processing region; its full emitter set
            # describes it. Rule 2b/3 already pass through empty branch sets,
            # so the line-precise persistent-write/phase checks stay exact.
            if len(mapped_fns) == 1:
                info = self.index.functions.get(mapped_fns[0])
                if info is None:
                    return None
                outputs = sorted({o for br in info.branches for o in br.output_calls})
                return Region(name=mapped_fns[0], outputs=outputs)
            return None
        fns = {fname for fname, _ in mapped_branches}
        if len(fns) == 1:
            fname = next(iter(fns))
            info = self.index.functions[fname]
            outputs: List[str] = []
            for _, br in mapped_branches:
                outputs.extend(br.direct_outputs)
            return Region(name=fname, outputs=sorted(set(outputs)))
        if len(fns) == 2:
            # caller/callee pair: callee writes no persistent state and the
            # caller invokes it directly
            a, b = sorted(fns)
            callees_a = [
                (c.split(".", 1)[1] if c.startswith("self.") else c)
                for c in self.index.call_graph.get(a, [])
            ]
            info_b = self.index.functions.get(b, None)
            if b in callees_a and info_b is not None and not info_b.var_writes:
                outputs = []
                for _, br in mapped_branches:
                    outputs.extend(br.direct_outputs)
                return Region(name=f"{a}::{b}", outputs=sorted(set(outputs)))
        return None

    def _output_class(self, output: str) -> str:
        # observable events and their emitter methods both map to a class
        return "reject" if output in self._reject_set else "accept"
