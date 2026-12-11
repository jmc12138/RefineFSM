"""LLMAuditor (doc 7.1 / stage 6): two strictly separated LLM interfaces.

- audit_local_difference: RFC + source slice + condition + return values +
  caller handling -> compliance judgment and future effect (audit record).
- propose_refinement: counterexample + source + current model -> variable /
  guard / state mapping candidates.

Constraints enforced here (doc 7.3):

- inputs contain only the relevant source slice, necessary caller/callee
  context, RFC excerpts, the model path and the explicit question;
- outputs must cite source locations and RFC clauses; missing context forces
  ``unresolved``;
- outputs are validated against schemas/audit.schema.json; findings without
  evidence citations never reach validation;
- every call is logged (model version, prompt template, input hash, raw
  output, temperature, token usage);
- the LLM never edits the model, never declares a vulnerability by itself
  and is never the property oracle: judgments become findings only after the
  Validator confirms them with replay/symbolic evidence.

Backends are pluggable: DeterministicBackend (rule-based, for tests and the
offline demo) and OpenAICompatBackend (any /chat/completions endpoint).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import jsonschema

from .ir import AuditFinding

SCHEMA_REQUIRED_KEYS = [
    "source_location", "condition", "observed_result", "rfc_clause",
    "compliance_judgment", "future_effect", "evidence", "refinement_candidate",
]


@dataclass
class SourceSlice:
    file: str
    function: str
    line_start: int
    line_end: int
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses_asdict(self)


def dataclasses_asdict(obj: Any) -> Any:
    import dataclasses

    return dataclasses.asdict(obj)


@dataclass
class AuditContext:
    """Everything the auditor may see for one local difference (7.3: inputs
    are bounded to the relevant slice)."""

    question: str
    source_location: str  # file:function:line
    condition: str
    observed_result: str
    caller_handling: str
    source_slice: Dict[str, Any]  # {file, function, line_start, line_end, text}
    caller_slice: Dict[str, Any] = field(default_factory=dict)
    rfc_excerpt: Dict[str, Any] = field(default_factory=dict)  # {clause, text, limits?}
    boundary_probe: Dict[str, Any] = field(default_factory=dict)
    # {input_field, value, accepted, observed_outputs}
    replay_evidence: Dict[str, Any] = field(default_factory=dict)
    model_context: Dict[str, Any] = field(default_factory=dict)
    # backlog 2.4: the analyzed implementation's OWN vendored source for the
    # observed outcome (adapter targets only; empty otherwise). The
    # source_slice above is the harness/adapter - the observation instrument;
    # these slices are where the protocol decision was actually made.
    implementation_slices: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class RefinementContext:
    question: str
    counterexample: Dict[str, Any]
    property_info: Dict[str, Any]  # {id, rfc, require_guard, statement}
    model_transitions: List[Dict[str, Any]]
    source_slice: Dict[str, Any]
    rfc_excerpt: Dict[str, Any] = field(default_factory=dict)


class LLMCallLog:
    def __init__(self, path: Optional[str]) -> None:
        self.path = path
        self.records: List[Dict[str, Any]] = []

    def log(self, **kw: Any) -> None:
        rec = {"ts": datetime.datetime.now().isoformat(timespec="seconds"), **kw}
        self.records.append(rec)
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------


class DeterministicBackend:
    """Rule-based stand-in with the same I/O contract as a real LLM.

    Used by the offline demo and the test suite; its decisions quote only the
    evidence present in the context it was given (so citation checking has
    teeth) and it returns ``unresolved`` whenever the context is incomplete -
    exactly the behavior the real backend is forced into.
    """

    name = "deterministic-mock"
    model = "mock-rules-1.0"

    def complete_json(self, template_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if template_id == "audit_local_difference":
            return self._audit(payload)
        if template_id == "propose_refinement":
            return self._refine(payload)
        if template_id == "explain_classification":
            return self._explain(payload)
        raise ValueError(f"unknown template {template_id}")

    def _audit(self, p: Dict[str, Any]) -> Dict[str, Any]:
        rfc = p.get("rfc_excerpt") or {}
        probe = p.get("boundary_probe") or {}
        replay = p.get("replay_evidence") or {}
        src = p.get("source_slice") or {}
        loc = p.get("source_location", "")
        if not rfc or not rfc.get("clause"):
            return self._unresolved(loc, p, "no RFC excerpt in context")
        if not src or not src.get("text"):
            return self._unresolved(loc, p, "no source slice in context")
        clause = rfc["clause"]
        evidence = [
            f"source:{src.get('file', '')}:{src.get('function', '')}:"
            f"{src.get('line_start', 0)}-{src.get('line_end', 0)}",
            f"rfc:{clause}",
        ]
        if replay:
            evidence.append(f"replay:{replay.get('run_id', '')}")

        # limit check: the RFC excerpt may carry machine-readable limits -
        # a plain int (backward-compat form: maximum) or a structured spec
        # {equals|max|min} / list of defined values (generative probing 2.1)
        limits = rfc.get("limits") or {}
        field_name = probe.get("input_field", "")
        spec = limits.get(field_name)
        violation = None  # (why-text, default guard when no model field)
        if spec is not None and probe.get("accepted"):
            value = probe.get("value")
            if isinstance(spec, list):
                if value not in spec:
                    violation = (f"not one of the defined values {spec}",
                                 {"field": field_name, "op": "==", "value": value})
            elif isinstance(spec, dict):
                if "equals" in spec:
                    if value != spec["equals"]:
                        violation = (f"!= required {spec['equals']}",
                                     {"field": field_name, "op": "!=",
                                      "value": spec["equals"]})
                elif "max" in spec:
                    if isinstance(value, int) and value > spec["max"]:
                        violation = (f"> maximum {spec['max']}",
                                     {"field": field_name, "op": ">",
                                      "value": spec["max"]})
                elif "min" in spec:
                    if isinstance(value, int) and value < spec["min"]:
                        violation = (f"< minimum {spec['min']}",
                                     {"field": field_name, "op": "<",
                                      "value": spec["min"]})
            elif isinstance(value, int) and value > spec:
                violation = (f"> maximum {spec}",
                             {"field": field_name, "op": ">", "value": spec})
        if violation is not None:
            why, default_guard = violation
            model_field = probe.get("model_field", "")
            fields_val = probe.get("fields") or {}
            if len(fields_val) > 1:
                # multi-field input event (generative probing 2.1): the
                # replay evidence is about the FULL record shape, so the
                # escalated transition guards exactly that valuation - one
                # conjunct per field - and never claims the varied field
                # alone generalizes across the others
                guard = {"and": [{"field": f, "op": "==", "value": v}
                                 for f, v in sorted(fields_val.items())]}
            elif model_field:
                # model-level encoding of the probe class (e.g. reason)
                guard = {"field": model_field,
                         "op": "==",
                         "value": probe.get("model_value", "")}
            else:
                guard = default_guard
            return {
                "source_location": loc,
                "condition": p.get("condition", ""),
                "observed_result": p.get("observed_result", ""),
                "rfc_clause": clause,
                "compliance_judgment": "violation",
                "future_effect": "output",
                "evidence": evidence + [
                    f"probe: {field_name}={value} accepted; RFC limit: {why}"
                ],
                "refinement_candidate": {
                    "kind": "add_transition",
                    "event": probe.get("event", ""),
                    "guard": guard,
                    "output_events": list(probe.get("observed_outputs", [])),
                    "rfc_evidence": clause,
                    "rationale": "implementation accepts inputs the RFC clause "
                                 "does not allow; the model must represent this "
                                 "branch so the property can catch the deviation",
                },
            }
        # backlog 3.4: a rejection is compliant only when it surfaces in the
        # RFC-mandated error CLASS. `limits` says which values must be
        # rejected; the excerpt's `reject_class` (same field keys, values =
        # the mandated class in this target's output vocabulary) says what
        # that rejection must look like. A rejected probe observed in a
        # DIFFERENT class is a wrong-class violation (tlslite-ng #469 is the
        # archetype: an undefined content type surfacing as record_overflow
        # instead of the generic bad-record rejection) - "not accepted" alone
        # no longer shortcuts to compliant. No reject_class for the field (or
        # no visible outputs) keeps the closed-world shortcut unchanged.
        if probe and not probe.get("accepted"):
            mandated = (rfc.get("reject_class") or {}).get(field_name)
            observed_outputs = list(probe.get("observed_outputs", []))
            if mandated and observed_outputs and mandated not in observed_outputs:
                fields_val = probe.get("fields") or {}
                if len(fields_val) > 1:
                    guard = {"and": [{"field": f, "op": "==", "value": v}
                                     for f, v in sorted(fields_val.items())]}
                elif probe.get("model_field"):
                    guard = {"field": probe["model_field"], "op": "==",
                             "value": probe.get("model_value", "")}
                else:
                    guard = {"field": field_name, "op": "==",
                             "value": probe.get("value")}
                return {
                    "source_location": loc,
                    "condition": p.get("condition", ""),
                    "observed_result": p.get("observed_result", ""),
                    "rfc_clause": clause,
                    "compliance_judgment": "violation",
                    "future_effect": "output",
                    "evidence": evidence + [
                        f"probe: {field_name}={probe.get('value')} rejected "
                        f"in class {observed_outputs}; RFC-mandated class: "
                        f"{mandated}"
                    ],
                    "refinement_candidate": {
                        "kind": "add_transition",
                        "event": probe.get("event", ""),
                        "guard": guard,
                        "output_events": observed_outputs,
                        "rfc_evidence": clause,
                        "rationale": "implementation rejects in the wrong "
                                     "error class; the model must represent "
                                     "this branch so the property can catch "
                                     "the deviation",
                    },
                }
        # caller handling uniform + no persistent writes seen -> compliant local
        # difference. Closed world over the loaded excerpt: a rejection never
        # contradicts a MUST-reject excerpt, and an accepted value that
        # violates no stated limit is compliant per the loaded spec (excerpt
        # silence is a coverage note, not an unresolved - the generative
        # probes hit exactly this: dlen=18432 control rejected by a real layer
        # stricter than the excerpt max, dlen=0 accepted with no length-min
        # in the excerpt; the live backend initially judged these
        # violation/unresolved from open-world reasoning about TLS)
        if probe and (not probe.get("accepted")
                      or not self._limit_applies(limits, probe)):
            return {
                "source_location": loc,
                "condition": p.get("condition", ""),
                "observed_result": p.get("observed_result", ""),
                "rfc_clause": clause,
                "compliance_judgment": "compliant",
                "future_effect": "none",
                "evidence": evidence,
                "refinement_candidate": None,
            }
        return self._unresolved(loc, p, "context insufficient to decide future effect")

    @staticmethod
    def _limit_applies(limits: Dict[str, Any], probe: Dict[str, Any]) -> bool:
        """True when the excerpt carries a limit for the probe's field whose
        violation by the observed value would make acceptance non-compliant
        (used only on the accepted path - the reverse of the violation check
        above, so an accepted value under no applicable limit reads as
        excerpt-silent, i.e. compliant per the loaded spec)."""
        spec = limits.get(probe.get("input_field", ""))
        if spec is None:
            return False
        value = probe.get("value")
        if isinstance(spec, list):
            return value not in spec
        if isinstance(spec, dict):
            if "equals" in spec:
                return value != spec["equals"]
            if "max" in spec:
                return isinstance(value, int) and value > spec["max"]
            if "min" in spec:
                return isinstance(value, int) and value < spec["min"]
        return isinstance(value, int) and value > spec

    def _refine(self, p: Dict[str, Any]) -> Dict[str, Any]:
        prop = p.get("property_info") or {}
        guard = prop.get("require_guard")
        rfc = (p.get("rfc_excerpt") or {}).get("clause") or prop.get("rfc", "")
        if not guard or not rfc:
            return {"status": "unresolved", "reason": "missing property guard or RFC clause"}
        return {
            "status": "proposed",
            "candidate": {
                "kind": "add_guard",
                "event": p.get("counterexample", {}).get("events", [{}])[-1].get("event", ""),
                "guard": guard,
                "rfc_evidence": rfc,
                "rationale": f"spec-required guard from {prop.get('id', '')}",
            },
        }

    def _explain(self, p: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 5 explanation: quote the rule that decided and its first
        evidence line - only what the payload itself states."""
        cls = p.get("classification") or {}
        rule = cls.get("details", {}).get("rule", "unknown-rule")
        category = cls.get("category", "?")
        first_ev = (cls.get("evidence") or ["no recorded evidence"])[0]
        return {
            "explanation": (
                f"rule {rule} classified {p.get('counterexample_id', '?')} as "
                f"{category}: {first_ev}"
            ),
            "extra_evidence": [],
        }

    @staticmethod
    def _unresolved(loc: str, p: Dict[str, Any], reason: str) -> Dict[str, Any]:
        return {
            "source_location": loc,
            "condition": p.get("condition", ""),
            "observed_result": p.get("observed_result", ""),
            "rfc_clause": "",
            "compliance_judgment": "unresolved",
            "future_effect": "none",
            "evidence": [f"reason:{reason}"],
            "refinement_candidate": None,
        }


class BackendError(RuntimeError):
    """The LLM endpoint failed (network/timeout/HTTP) after retries.

    Callers turn this into an ``unresolved`` record, never a crash: a failed
    backend call is not evidence of anything (doc 7.3).
    """


class OpenAICompatBackend:
    """Any /chat/completions endpoint (vLLM, Ollama-openai, OpenAI...).

    Not exercised in the offline demo; wired so the same contract can run
    against a real model by config. All responses pass through the same
    schema validation and logging as the deterministic backend. Reasoning
    models may spend minutes before ``content`` appears, so the default
    read timeout is generous; transient failures (network errors and the
    common transient HTTP codes) get up to two retries with short
    exponential backoff. A provider 200 whose body is not a usable
    completion (refusal, content filter, reasoning-routed or fenced
    output) is a BackendError, never a raw KeyError/TypeError crash: a
    failed backend call is not evidence of anything (doc 7.3).
    """

    _TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
    _RETRY_BACKOFF_S = (1.5, 3.0)  # capped so the worst case stays under ~10 s

    def __init__(self, base_url: str, model: str, api_key_env: str = "",
                 temperature: float = 0.0, timeout_s: float = 300.0,
                 max_retries: int = 2) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.name = "openai-compat"
        host = (urllib.parse.urlsplit(self.base_url).hostname or "").lower()
        if (api_key_env and not os.environ.get(api_key_env)
                and host not in ("localhost", "127.0.0.1", "::1")):
            # config error before any request: with the env var unset every
            # call would go unauthenticated to a paid endpoint (401 per
            # call, degrading the run to an all-unresolved contract)
            raise ValueError(
                f"api_key_env {api_key_env!r} is not set; refusing to send "
                f"unauthenticated requests to {host or self.base_url} "
                f"(set the env var or use a local endpoint)"
            )

    def complete_json(self, template_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        # the LLM sees only the de-answered view of the payload (2.3); the
        # full payload stays engine-to-engine for the rule backend
        prompt = _render_prompt(template_id, _llm_visible_payload(template_id, payload))
        body = json.dumps(self._request_body(prompt)).encode()
        headers = self._headers()
        last_err: Exception | None = None
        data: Dict[str, Any] = {}
        status: int | None = None
        for _attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                self._chat_url(), data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    status = getattr(resp, "status", None)
                    raw = resp.read()
                try:
                    data = json.loads(raw.decode())
                except ValueError as e:
                    raise BackendError(
                        f"{self.name}: provider {status} response is not "
                        f"usable JSON ({type(e).__name__}: {e}; "
                        f"body[:200]: {raw[:200]!r})"
                    ) from e
                break
            except urllib.error.HTTPError as e:
                if (e.code in self._TRANSIENT_HTTP_CODES
                        and _attempt < self.max_retries):
                    last_err = e
                    time.sleep(self._backoff_s(_attempt))
                    continue
                detail = e.read()[:300].decode("utf-8", "replace")
                raise BackendError(
                    f"{self.name} HTTP {e.code} from {self.base_url} "
                    f"after {_attempt + 1} attempt(s): {detail}"
                ) from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e
                if _attempt < self.max_retries:
                    time.sleep(self._backoff_s(_attempt))
                continue
        else:
            raise BackendError(
                f"{self.name} failed after {self.max_retries + 1} attempts: "
                f"{type(last_err).__name__}: {last_err}"
            )
        content, usage = self._extract_content_usage(data, status)
        if not isinstance(content, str) or not content.strip():
            raise BackendError(
                f"{self.name}: provider {status} response has no usable "
                f"{self._CONTENT_FIELD} "
                f"(got {type(content).__name__}; refusal/filtered?)"
            )
        text = self._strip_code_fences(content)
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            # fenced text that still fails: trim to the outermost braces
            # (prose around the object); genuinely unparseable text keeps
            # the _parse_error path below
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(text[start:end + 1])
                except (json.JSONDecodeError, TypeError):
                    parsed = {"_parse_error": content[:2000]}
            else:
                parsed = {"_parse_error": content[:2000]}
        parsed["_usage"] = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
        return parsed

    # -- protocol hooks: everything transport-specific lives here, so the
    # anthropic-compat subclass reuses the whole retry/parse pipeline above

    _CONTENT_FIELD = "choices[0].message.content"

    def _chat_url(self) -> str:
        return self.base_url + "/chat/completions"

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env and os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
        return headers

    def _request_body(self, prompt: str) -> Dict[str, Any]:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }

    def _extract_content_usage(self, data: Dict[str, Any],
                               status: int | None) -> tuple:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(
                f"{self.name}: provider {status} response missing "
                f"{self._CONTENT_FIELD} ({type(e).__name__}: {e!r}; "
                f"refusal/filtered?)"
            ) from e
        usage = data.get("usage", {})
        return content, usage

    def _backoff_s(self, attempt: int) -> float:
        """Sleep before retry ``attempt + 1``; capped at the last configured
        delay so an unusually large max_retries cannot stretch the wait."""
        return self._RETRY_BACKOFF_S[min(attempt, len(self._RETRY_BACKOFF_S) - 1)]

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """Drop a markdown code fence (```json ... ``` or ``` ... ```)
        around the payload; some gateways emit it even with
        response_format=json_object."""
        stripped = text.strip()
        if stripped.startswith("```"):
            first_nl = stripped.find("\n")
            if first_nl != -1:
                stripped = stripped[first_nl + 1:]
                close = stripped.rfind("```")
                if close != -1:
                    stripped = stripped[:close]
        return stripped.strip()


class AnthropicCompatBackend(OpenAICompatBackend):
    """Anthropic Messages-protocol backend (``anthropic-compat``).

    Subscription plans (e.g. Zhipu's GLM coding plan) are served at an
    Anthropic-compatible endpoint (``https://open.bigmodel.cn/api/anthropic``,
    the ``ANTHROPIC_BASE_URL`` in the user's settings) rather than the
    pay-per-use OpenAI-style ``/api/paas/v4`` - the SAME token against the
    OpenAI endpoint is billed per-call and dies on balance (HTTP 429 code
    1113). Claude Code itself authenticates there with
    ``ANTHROPIC_AUTH_TOKEN`` as ``Authorization: Bearer``; this backend
    mirrors that wire form: POST ``{base}/v1/messages`` with the system
    prompt as a top-level ``system`` field, a required ``max_tokens``,
    ``anthropic-version`` header, and the answer read from ``content[].text``.

    Everything else - retry policy, shape guards, fence stripping, JSON
    brace trimming, ``_usage`` tagging, the de-answered prompt rendering -
    is inherited unchanged from the shared pipeline in
    OpenAICompatBackend.complete_json (only the four protocol hooks differ).
    """

    _TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504, 529})  # + overloaded

    _CONTENT_FIELD = "content[].text"

    def __init__(self, *args, max_tokens: int = 16384, **kwargs) -> None:
        # the Messages API REQUIRES max_tokens; generous default - the
        # pipeline's answers are small JSON objects, and a truncation here
        # surfaces as an honest parse-error/unresolved, never a hang
        self.max_tokens = max_tokens
        super().__init__(*args, **kwargs)
        self.name = "anthropic-compat"

    def _chat_url(self) -> str:
        return self.base_url + "/v1/messages"

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json",
                   "anthropic-version": "2023-06-01"}
        if self.api_key_env and os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
        return headers

    def _request_body(self, prompt: str) -> Dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": _SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }

    def _extract_content_usage(self, data: Dict[str, Any],
                               status: int | None) -> tuple:
        # content is a list of blocks; concatenate the text ones (a thinking
        # block may precede the answer block on reasoning-routed models)
        blocks = data.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise BackendError(
                f"{self.name}: provider {status} response missing "
                f"{self._CONTENT_FIELD} "
                f"(content={type(blocks).__name__}; refusal/filtered?)"
            )
        text_parts = [b.get("text", "") for b in blocks
                      if isinstance(b, dict) and b.get("type") == "text"]
        content = "".join(text_parts)
        usage = data.get("usage", {}) or {}
        # Anthropic names them input/output tokens; the shared pipeline and
        # the call log speak prompt/completion
        return content, {
            "prompt_tokens": usage.get("prompt_tokens",
                                       usage.get("input_tokens")),
            "completion_tokens": usage.get("completion_tokens",
                                           usage.get("output_tokens")),
        }


_SYSTEM_PROMPT = (
    "You are a protocol-implementation auditor. You receive JSON context "
    "(source slices, RFC excerpts, replay evidence). Answer ONLY with a JSON "
    "object matching the requested schema. Cite only source lines and clauses "
    "present in the context. If the context is insufficient, output "
    "compliance_judgment=unresolved. You do not declare vulnerabilities; you "
    "report judgments with evidence."
)

_PROMPTS = {
    "audit_local_difference": (
        "Audit this local difference in one processing region.\nContext:\n"
        "{payload}\n\nReturn JSON with keys: source_location, condition, "
        "observed_result, rfc_clause, compliance_judgment "
        "(compliant|violation|unresolved), future_effect "
        "(none|persistent-state|caller-control-flow|output), evidence (list of "
        "citations), refinement_candidate (null or object with kind "
        "(add_guard|add_transition|add_variable), event, guard, output_events, "
        "rfc_evidence). future_effect must be 'none' unless the judgment is a "
        "violation; a compliant or unresolved difference has no model effect. "
        "Judgment is CLOSED WORLD over the provided rfc_excerpt only: judge "
        "violation ONLY when boundary_probe.accepted is true AND the probe "
        "value contradicts a limit in rfc_excerpt.limits for that field. A "
        "probe whose record was rejected or not processed (accepted=false) is "
        "compliant - rejection never contradicts a MUST-reject excerpt. "
        "EXCEPT for the error CLASS of the rejection (backlog 3.4): when "
        "rfc_excerpt.reject_class maps the probe's input_field to a mandated "
        "rejection class and boundary_probe.observed_outputs is non-empty "
        "without that class, the implementation rejected in the WRONG class - "
        "judge violation with future_effect=output and an add_transition "
        "candidate carrying the observed outputs (the RFC mandates the class "
        "of the rejection, not only its occurrence). An "
        "accepted value that violates no stated limit is compliant per the "
        "provided excerpt; excerpt silence about a value is compliance, not "
        "unresolved. If boundary_probe is absent (local-difference audit "
        "without a probe), judge from the excerpt TEXT against condition and "
        "observed_result instead: violation only when the excerpt text "
        "explicitly forbids what the observed result shows was accepted or "
        "processed, and unresolved when the excerpt text does not address the "
        "observed difference (text silence on an unprobed difference leaves "
        "the question open). Use unresolved ONLY when the context is "
        "materially incomplete (missing excerpt, source slice or replay "
        "outcome), or for that text-silence case - never because you know "
        "protocol facts the excerpt does not state. "
        "rfc_clause must be the clause identifier EXACTLY as given in "
        "rfc_excerpt.clause (for example \"RFC 8446 section 6.1\") - never "
        "paraphrase it and never append excerpt text. "
        "implementation_slices, when present, are the analyzed "
        "implementation's OWN vendored source for the observed outcome (the "
        "source_slice is the harness that observed it, not the code that "
        "decided it): read them to see what the implementation actually "
        "checked before accepting or rejecting, cite them with the same "
        "source:file:function:start-end grammar, and never treat their "
        "absence as incomplete context - they are supplementary anchors, not "
        "a required input."
    ),
    "propose_refinement": (
        "Propose a model refinement candidate for this counterexample.\n"
        "Context:\n{payload}\n\nKinds: add_guard RESTRICTS when an existing "
        "transition may fire - use it when the spec says an event may only be "
        "answered under a condition, with guard = that required condition. "
        "Derive the guard yourself from rfc_excerpt and the counterexample "
        "trace (fields, values, the transition it fires); no precomputed "
        "condition is provided. add_transition ADDS a new behavior and MUST "
        "list its output_events; "
        "an add_transition with no output events changes nothing observable "
        "and is rejected. rfc_evidence must be the clause identifier EXACTLY "
        "as given in rfc_excerpt.clause (for example \"RFC 8446 section 6.1\") - "
        "never paraphrase it and never append excerpt text.\n\n"
        "Return JSON: {{status: proposed|unresolved, "
        "candidate: {{kind: add_guard|add_transition, event, guard, "
        "output_events, variable_updates, rfc_evidence, rationale}}, reason}}."
    ),
    "explain_classification": (
        "A deterministic rule engine has already classified this counterexample "
        "(category, rule, evidence below). Explain the classification in plain "
        "language: why this category and not the neighboring ones.\nContext:\n"
        "{payload}\n\nReturn JSON: {{explanation: string, extra_evidence: list "
        "of source/rfc citations present in the context}}. The explanation "
        "never changes the category; cite nothing that is not in the context."
    ),
    # §9.2 one-shot extraction baseline (backlog 2.5): ONE call must produce
    # the whole model - no iterative refinement, no replay, no audit loop.
    # The deterministic backend deliberately does NOT implement this template
    # (it raises on unknown ids), which is what makes the baseline honestly
    # live-only instead of silently mocked.
    "oneshot_extract": (
        "Extract the complete state machine of this protocol implementation in "
        "ONE shot: all states and all transitions. You are given the "
        "implementation's entry-point source, the RFC excerpt texts it is "
        "audited against, the protocol phases, and the event/output "
        "vocabularies. There is no refinement loop, no replay and no second "
        "call - this single answer is the extracted model.\nContext:\n"
        "{payload}\n\nReturn JSON: {{states: [string], transitions: [{{event, "
        "guard, outputs, rfc}}]}}. states lists state names (use the given "
        "phases unless the code clearly dictates others). Each transition: "
        "event from the given event vocabulary; guard is the condition under "
        "which the transition fires, as a JSON object {{var, op, value}} or "
        "{{and: [conditions]}} or null when unconditional; outputs lists "
        "output events from the given output vocabulary in emission order; "
        "rfc is the clause identifier EXACTLY as given in an rfc_excerpts "
        "key or an event's rfc_clause, or the empty string. Include a "
        "transition for every distinct branch you can identify in the source, "
        "including error/reject paths. Do not invent events, outputs or "
        "clauses that are not in the context."
    ),
    # learner key-point selection: the LLM picks the AUTH / ACCESS-CONTROL /
    # PRIVILEGE decision lines in a fixed fragment; those lines become the
    # instrumentation MERGE BARRIERS (docs/method-learner.md) - symbols whose
    # behavior differs there never merge, whatever the rest of the trace does.
    # Live-only by construction (the deterministic backend raises on it).
    "select_key_points": (
        "Select the instrumentation KEY POINTS of this protocol code: the "
        "lines where it makes AUTHENTICATION, ACCESS-CONTROL or PRIVILEGE "
        "decisions (verifying a peer, gating a message type on auth state, "
        "choosing an error/privilege class, enforcing a security limit). You "
        "are given one function with line numbers.\nContext:\n"
        "{payload}\n\nReturn JSON: {{key_points: [{{line: int, kind: "
        "auth|access-control|privilege, why: string}}]}}. Only lines present "
        "in the context; every point must name the decision it guards; order "
        "by line. A line that merely parses data or formats an output is NOT "
        "a key point."
    ),
    "select_state_variables": (
        "Select the STATE VARIABLES of this protocol implementation. You "
        "are given the session-context structs/globals reachable from the "
        "packet receive call chain, their read/write sites and the handshake "
        "dispatch conditions.\nContext:\n{payload}\n\nSelect only fields "
        "that persist across messages and gate or select later protocol "
        "behavior: handshake phase/cursor enums, peer-authentication "
        "results, key/negotiation state, message-order flags. Do NOT select "
        "buffers, cursors/lengths, byte or sequence counters, last-error or "
        "alert registers, per-message scratch, IVs, or key material. Return "
        "JSON: {{\"v_state\": [{{\"id\": string, \"role\": "
        "\"phase|auth|keys|negotiation\", \"why\": string, \"writable\": "
        "bool}}], \"v_und\": [{{\"id\": string, \"why\": string}}], "
        "\"rejected\": [{{\"id\": string, \"why\": string}}]}}. Every id "
        "must be one of candidate_fields[].id; closed world, no invented "
        "fields."
    ),
}


def _render_prompt(template_id: str, payload: Dict[str, Any]) -> str:
    return _PROMPTS[template_id].format(payload=json.dumps(payload, ensure_ascii=False, indent=1))


def _llm_visible_payload(template_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """The model-visible view of a backend payload (backlog 2.3, de-answer).

    For propose_refinement this drops ``property_info.require_guard`` - the
    fix condition itself. Feeding it verbatim to the proposer made demo
    convergence near-construction-guaranteed: the "proposal" was a readback.
    The live model must DERIVE the guard from the RFC excerpt, the
    counterexample trace and the source slice; the offline deterministic
    backend is rule-based and keeps reading the structured field from the
    full payload it receives. The call log hashes this LLM-visible view, so
    ``input_hash`` records exactly what the model saw."""
    if template_id != "propose_refinement":
        return payload
    prop = payload.get("property_info")
    if not isinstance(prop, dict) or "require_guard" not in prop:
        return payload
    return {**payload, "property_info": {k: v for k, v in prop.items()
                                         if k != "require_guard"}}


_KIND_ALIASES = {
    "guard": "add_guard",
    "transition": "add_transition",
    "variable": "add_variable",
}


def _same_file(cited: str, provided: str) -> bool:
    """Path-form absorption for source citations (backlog 2.4): the harness
    slice carries the absolute IO path while vendored anchor slices carry the
    config-relative canonical form, and live models echo either. Exact or
    normalized equality first; otherwise a shared suffix of at least two path
    components (``../targets/tlslite_ng/harness.py`` vs
    ``/work/targets/tlslite_ng/harness.py``) counts as the same file - a
    bare filename match would be too weak."""
    if cited == provided:
        return True
    c = os.path.normpath(cited).replace(os.sep, "/")
    p = os.path.normpath(provided).replace(os.sep, "/")
    if c == p:
        return True
    c_parts, p_parts = c.split("/"), p.split("/")
    return any(c_parts[-i:] == p_parts[-i:]
               for i in range(2, min(len(c_parts), len(p_parts)) + 1))


def _normalize_candidate_kind(candidate: Any) -> Any:
    """Real models frequently emit near-miss enum values ('guard' instead of
    'add_guard'); normalize deterministically so a substantively correct
    judgment is not discarded on a naming mismatch. The raw output stays in
    the call log and the candidate still goes through schema validation,
    feasibility checks and replay (doc 7.3)."""
    if isinstance(candidate, dict) and candidate.get("kind") in _KIND_ALIASES:
        candidate = dict(candidate)
        candidate["kind"] = _KIND_ALIASES[candidate["kind"]]
    return candidate


# --------------------------------------------------------------------------
# auditor
# --------------------------------------------------------------------------


class LLMAuditor:
    def __init__(self, backend: Any, schemas_dir: str, log: LLMCallLog) -> None:
        self.backend = backend
        self.log = log
        with open(os.path.join(schemas_dir, "audit.schema.json"), "r", encoding="utf-8") as fh:
            self.audit_schema = json.load(fh)

    # -- interface 0: explain a classification (doc stage 5) --------------------

    def explain_classification(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Post-hoc explanation of a deterministic classification. The result
        is recorded for auditability only: it can never change the category
        and its citations are not evidence (7.3). Failures degrade to a
        recorded note, never an error."""
        try:
            raw = self.backend.complete_json("explain_classification", payload)
        except BackendError as e:
            self._log_call("explain_classification", payload,
                           {"_backend_error": str(e)}, False, "backend-error")
            return {"explanation": f"backend-error:{e}", "extra_evidence": []}
        # keys must be PRESENT and well-typed: .get() defaults would let a
        # garbage dict (e.g. {"_parse_error": ...}) log as schema_valid
        ok = (isinstance(raw, dict)
              and isinstance(raw.get("explanation"), str)
              and isinstance(raw.get("extra_evidence"), list)
              and all(isinstance(e, str) for e in raw["extra_evidence"]))
        self._log_call("explain_classification", payload, raw, ok,
                       "ok" if ok else "shape-invalid")
        if not ok:
            return {
                "explanation": str(raw.get("explanation", "")) if isinstance(raw, dict) else "",
                "extra_evidence": [e for e in raw.get("extra_evidence", [])
                                   if isinstance(e, str)] if isinstance(raw, dict) else [],
            }
        return {"explanation": raw["explanation"], "extra_evidence": raw["extra_evidence"]}

    # -- interface 1: local compliance audit -----------------------------------

    def audit_local_difference(self, ctx: AuditContext) -> AuditFinding:
        payload = {
            "question": ctx.question,
            "source_location": ctx.source_location,
            "condition": ctx.condition,
            "observed_result": ctx.observed_result,
            "caller_handling": ctx.caller_handling,
            "source_slice": ctx.source_slice,
            "caller_slice": ctx.caller_slice,
            "rfc_excerpt": ctx.rfc_excerpt,
            "boundary_probe": ctx.boundary_probe,
            "replay_evidence": ctx.replay_evidence,
            "model_context": ctx.model_context,
            "implementation_slices": ctx.implementation_slices,
        }
        try:
            raw = self.backend.complete_json("audit_local_difference", payload)
        except BackendError as e:
            # never drop silently: a failed backend call becomes an unresolved
            # record so the pipeline records it instead of crashing (7.3)
            finding = AuditFinding(
                source_location=ctx.source_location,
                condition=ctx.condition,
                observed_result=ctx.observed_result,
                rfc_clause="",
                compliance_judgment="unresolved",
                future_effect="none",
                evidence=[f"backend-error:{e}"],
                refinement_candidate=None,
            )
            self._log_call("audit_local_difference", payload,
                           {"_backend_error": str(e)}, False, "unresolved")
            return finding
        finding = self._to_finding(raw, ctx)
        valid, err = self._validate_finding(finding)
        self._log_call("audit_local_difference", payload, raw, valid,
                       finding.compliance_judgment if valid else "schema-invalid")
        if not valid and isinstance(raw, dict) and "_backend_error" not in raw:
            # bounded repair round (backlog 1.14), mirroring propose_refinement:
            # a schema-invalid response gets ONE re-ask carrying the validation
            # error; a success there is tagged -after-repair. The deterministic
            # backend always validates, so demos never enter this path.
            repair_payload = {**payload, "validation_feedback":
                              f"your previous response failed schema validation "
                              f"({err}); return the corrected JSON with every "
                              f"required key"}
            try:
                raw = self.backend.complete_json("audit_local_difference", repair_payload)
            except BackendError as e:
                # the repair attempt itself failed: log it, keep the honest
                # unresolved record below (first response's schema error)
                self._log_call("audit_local_difference", repair_payload,
                               {"_backend_error": str(e)}, False, "backend-error")
                raw = {"_backend_error": str(e)}
            else:
                finding = self._to_finding(raw, ctx)
                valid, err = self._validate_finding(finding)
                self._log_call("audit_local_difference", repair_payload, raw, valid,
                               (finding.compliance_judgment if valid else "schema-invalid")
                               + ("-after-repair" if valid else ""))
        if not valid:
            # never drop silently: keep an unresolved record with the error
            finding = AuditFinding(
                source_location=ctx.source_location,
                condition=ctx.condition,
                observed_result=ctx.observed_result,
                rfc_clause="",
                compliance_judgment="unresolved",
                future_effect="none",
                evidence=[f"schema-validation-failed:{err}"],
                refinement_candidate=None,
            )
        # evidence citations must resolve against the provided context (7.3)
        finding = self._check_citations(finding, ctx)
        return finding

    # -- interface 2: refinement proposal ----------------------------------------

    def propose_refinement(self, ctx: RefinementContext) -> Dict[str, Any]:
        payload = {
            "question": ctx.question,
            "counterexample": ctx.counterexample,
            "property_info": ctx.property_info,
            "model_transitions": ctx.model_transitions,
            "source_slice": ctx.source_slice,
            "rfc_excerpt": ctx.rfc_excerpt,
        }
        try:
            raw = self.backend.complete_json("propose_refinement", payload)
        except BackendError as e:
            self._log_call("propose_refinement",
                           _llm_visible_payload("propose_refinement", payload),
                           {"_backend_error": str(e)}, False, "unresolved")
            return {"status": "unresolved", "reason": f"backend-error:{e}"}
        # bounded self-repair (doc 7.3 proposal -> validation -> revision): an
        # invalid candidate gets ONE re-ask carrying why it was rejected - the
        # live glm-5.1 ssh run proposed an add_transition with empty
        # output_events (an inert transition) where the spec reading called
        # for add_guard; feedback converts the phrasing miss instead of
        # losing the refinement. A GARBLED response (parse error) is repair
        # input, not the model declining - only a well-formed "unresolved"
        # status is respected as a refusal. A second failure stays honestly
        # unresolved; a success on the repair round is tagged in the call log
        # (-after-repair) so repair frequency is measurable, not folklore.
        feedback = ""
        reason = "no candidate"
        for _round in (1, 2):
            garbled = (isinstance(raw, dict)
                       and ("_parse_error" in raw or "_backend_error" in raw))
            candidate = _normalize_candidate_kind(
                raw.get("candidate") if isinstance(raw, dict) else None)
            status = raw.get("status", "unresolved") if isinstance(raw, dict) else "unresolved"
            ok = status == "proposed" and self._validate_candidate(candidate)
            self._log_call("propose_refinement",
                           _llm_visible_payload("propose_refinement", payload),
                           raw, ok,
                           ("proposed" if ok else "unresolved")
                           + ("-after-repair" if ok and _round == 2 else ""))
            if ok:
                # normalize the evidence contract at the boundary: real models
                # may cite clauses as a list; downstream (Refiner) wants one
                # clause string
                candidate = dict(candidate)
                if isinstance(candidate.get("rfc_evidence"), list):
                    candidate["rfc_evidence"] = "; ".join(
                        str(x).strip() for x in candidate["rfc_evidence"]
                        if str(x).strip()
                    )
                return {"status": "proposed", "candidate": candidate}
            if garbled:
                reason = ("previous response was not valid JSON; answer with "
                          "ONLY the JSON object, no prose, no code fences")
            elif status != "proposed":
                # the model itself declined: respect it, no retry
                return {"status": "unresolved",
                        "reason": raw.get("reason", "no candidate")
                        if isinstance(raw, dict) else "no candidate"}
            else:
                reason = self._candidate_rejection_reason(candidate)
            if _round == 1:
                feedback = (f"your candidate was rejected: {reason}. "
                            "Propose a corrected candidate.")
                payload = {**payload, "validation_feedback": feedback}
                try:
                    raw = self.backend.complete_json("propose_refinement", payload)
                except BackendError as e:
                    return {"status": "unresolved",
                            "reason": f"retry-backend-error:{e}"}
        return {"status": "unresolved",
                "reason": "candidate invalid after validation-feedback re-ask: " + reason}

    # -- validation helpers --------------------------------------------------------

    def _to_finding(self, raw: Dict[str, Any], ctx: AuditContext) -> AuditFinding:
        data = {k: raw.get(k) for k in SCHEMA_REQUIRED_KEYS}
        data["refinement_candidate"] = _normalize_candidate_kind(data.get("refinement_candidate"))
        data["evidence"] = [str(e) for e in (data.get("evidence") or [])]
        kwargs = {k: v for k, v in data.items() if v is not None}
        for k in SCHEMA_REQUIRED_KEYS:
            kwargs.setdefault(k, None if k == "refinement_candidate" else ("" if k != "evidence" else []))
        return AuditFinding(**kwargs)

    def _validate_finding(self, f: AuditFinding) -> tuple:
        try:
            jsonschema.validate(f.to_dict(), self.audit_schema)
            return True, None
        except jsonschema.ValidationError as e:
            return False, e.message

    def _check_citations(self, f: AuditFinding, ctx: AuditContext) -> AuditFinding:
        """Every source/rfc/replay citation must resolve against the given
        context; otherwise the finding degrades to unresolved (7.3: 证据引用).

        Boundary absorption (backlog 2.4): with vendored implementation
        slices in context, live models ANNOTATE their citations - observed
        on glm-5.1: ``rfc:<clause>:"<excerpt quote>"``, ``source:<file>:
        <fn>:<s>-<e>: '<code gloss>'`` - cite SUBRANGES of a provided slice,
        or echo the harness path in the config-relative form the anchor
        slices carry. The LOCATOR must still resolve exactly (known clause,
        known slice, cited range inside it); trailing gloss after the
        locator is commentary, not part of the reference. A gloss that
        would EXTEND the locator (``1-1`` cited as ``1-10``) still fails:
        it must start with a non-alphanumeric character."""
        slices: List[Dict[str, Any]] = []
        for key in ("source_slice", "caller_slice"):
            sl = getattr(ctx, key) or {}
            if sl.get("file"):
                slices.append(sl)
        # the vendored implementation slices follow the same
        # source:file:function:start-end grammar - citing the real
        # implementation locus must not degrade the finding
        slices.extend(s for s in (ctx.implementation_slices or []) if s.get("file"))
        clause = (ctx.rfc_excerpt or {}).get("clause")
        run_id = (ctx.replay_evidence or {}).get("run_id")

        def prefix_ok(ev: str, allowed: str) -> bool:
            return (ev == allowed or (ev.startswith(allowed)
                                      and not ev[len(allowed):len(allowed) + 1].isalnum()))

        def source_ok(ev: str) -> bool:
            m = re.match(r"^source:(.+):([^:]+):(\d+)-(\d+)(?:\D.*)?$", ev)
            if m is None:
                return False
            file_, fn = m.group(1), m.group(2)
            lo, hi = int(m.group(3)), int(m.group(4))
            for sl in slices:
                if sl.get("function", "") != fn:
                    continue
                if not _same_file(file_, str(sl.get("file", ""))):
                    continue
                if sl.get("line_start", 0) <= lo <= hi <= sl.get("line_end", 0):
                    return True
            return False

        def rfc_ok(ev: str) -> bool:
            return bool(clause) and prefix_ok(ev, f"rfc:{clause}")

        def replay_ok(ev: str) -> bool:
            return bool(run_id) and prefix_ok(ev, f"replay:{run_id}")

        bad = [
            ev for ev in f.evidence
            if ev.split(":", 1)[0] in ("source", "rfc", "replay")
            and not (rfc_ok(ev) or replay_ok(ev) or source_ok(ev))
        ]
        if bad:
            return AuditFinding(
                source_location=f.source_location,
                condition=f.condition,
                observed_result=f.observed_result,
                rfc_clause="",
                compliance_judgment="unresolved",
                future_effect="none",
                evidence=[f"citation-check-failed:{bad}"],
                refinement_candidate=None,
            )
        return f

    @staticmethod
    def _candidate_rejection_reason(c: Any) -> str:
        """Mirror of _validate_candidate that says WHY - the self-repair
        re-ask carries this back to the model (doc 7.3 revision round)."""
        if not isinstance(c, dict):
            return "candidate must be a JSON object"
        if c.get("kind") not in ("add_guard", "add_transition", "add_variable"):
            return f"unknown kind {c.get('kind')!r} (use add_guard or add_transition)"
        if not c.get("rfc_evidence"):
            return "rfc_evidence (the RFC clause justifying the change) is required"
        if c.get("kind") in ("add_guard", "add_transition") and not c.get("event"):
            return "event is required"
        guard = c.get("guard")
        if c.get("kind") == "add_guard" and not (isinstance(guard, dict) or isinstance(guard, str)):
            return "add_guard needs a guard (structured predicate or source-level condition)"
        if c.get("kind") == "add_transition" and not c.get("output_events"):
            return ("an add_transition with no output_events changes nothing "
                    "observable; to RESTRICT when an existing transition "
                    "fires, use add_guard with the required condition")
        return "invalid candidate"

    @staticmethod
    def _validate_candidate(c: Any) -> bool:
        if not isinstance(c, dict):
            return False
        if c.get("kind") not in ("add_guard", "add_transition", "add_variable"):
            return False
        if not c.get("rfc_evidence"):
            return False
        if c.get("kind") in ("add_guard", "add_transition") and not c.get("event"):
            return False
        guard = c.get("guard")
        if c.get("kind") == "add_guard" and not (isinstance(guard, dict) or isinstance(guard, str)):
            return False
        if c.get("kind") == "add_transition" and not c.get("output_events"):
            return False
        return True

    def _log_call(self, interface: str, payload: Dict[str, Any], raw: Any,
                  schema_valid: bool, decision: str) -> None:
        input_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        usage = {}
        if isinstance(raw, dict):
            usage = raw.pop("_usage", {}) or {}
        self.log.log(
            interface=interface,
            backend=getattr(self.backend, "name", type(self.backend).__name__),
            model=getattr(self.backend, "model", "unknown"),
            template_id=interface,
            input_hash=input_hash,
            temperature=getattr(self.backend, "temperature", 0.0),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            raw_output=json.dumps(raw, default=str)[:4000],
            schema_valid=schema_valid,
            decision=decision,
        )


def make_auditor(target_cfg, run_dir: str, schemas_dir: str) -> LLMAuditor:
    """Build the auditor from target config (llm section)."""
    llm_cfg = target_cfg.llm if hasattr(target_cfg, "llm") else {}
    backend_cfg = llm_cfg.get("backend", "deterministic") if isinstance(llm_cfg, dict) else "deterministic"
    log = LLMCallLog(os.path.join(run_dir, "llm_calls.jsonl"))
    if backend_cfg == "openai-compat":
        backend = OpenAICompatBackend(
            base_url=llm_cfg.get("base_url", ""),
            model=llm_cfg.get("model", ""),
            api_key_env=llm_cfg.get("api_key_env", ""),
            temperature=float(llm_cfg.get("temperature", 0.0)),
            timeout_s=float(llm_cfg.get("timeout_s", 300.0)),
        )
    elif backend_cfg == "anthropic-compat":
        # subscription endpoints (GLM coding plan): Messages protocol, the
        # token authenticates as Authorization: Bearer (ANTHROPIC_AUTH_TOKEN)
        backend = AnthropicCompatBackend(
            base_url=llm_cfg.get("base_url", ""),
            model=llm_cfg.get("model", ""),
            api_key_env=llm_cfg.get("api_key_env", ""),
            temperature=float(llm_cfg.get("temperature", 0.0)),
            timeout_s=float(llm_cfg.get("timeout_s", 300.0)),
            max_tokens=int(llm_cfg.get("max_tokens", 16384)),
        )
    else:
        backend = DeterministicBackend()
    return LLMAuditor(backend, schemas_dir, log)
