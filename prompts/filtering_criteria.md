# RefineFSM State-Variable ($V_{\text{state}}$) Selection Criteria & Reproducibility Protocol

This directory archives the exact system prompt (`system_prompt.txt`), task prompt (`select_state_variables_prompt.txt`), formal JSON output schema (`select_state_variables_schema.json`), full prompt template catalog (`all_prompt_templates.json`), saved live LLM selection output (`saved_llm_runs/wolfssl_tls12_glm51_selection.json`), non-LLM static/heuristic baseline evaluation (`vstate_baselines_results.json`), and empirical observed value-domain cardinalities (`observed_value_domains.json`).

## 1. Two-Stage Extraction + Semantic Filtering Pipeline (`src/refinefsm/paper/statevars.py`)

### Stage 1: Static Candidate Extraction ($V_{\text{raw}}$)
- Parses session-context struct definitions and packet-receive/handshake dispatcher call chains (`CSourceExtractor` / Clang AST record layouts and `llvm-dwarfdump` in Docker builds; `PySourceExtractor` for Python targets).
- Records for each candidate field `id`: owning struct, C type, read functions, write functions, branch-gating functions (`gates`), declaration sites, and dispatch condition summaries.

### Stage 2: Closed-World LLM Semantic Selection (`StateVariableSelector`)
- **System prompt:** verbatim in `system_prompt.txt`.
- **User prompt:** verbatim in `select_state_variables_prompt.txt`, serialized with JSON payload `{protocol, role, entry_points, candidate_fields, dispatches}`.
- **Closed-world constraint:** Every returned `id` MUST belong to `candidate_fields[].id`; any hallucinated identifier is silently discarded by `allowed = {c.id for c in extraction.candidates}`.
- **Explicit Inclusion Criteria** (classified into `role in {phase, auth, keys, negotiation}`):
  1. **Cross-message persistence:** Value persists across packet boundaries in the session context.
  2. **Control-flow gating:** Field gates or selects subsequent protocol behavior in handshake/message dispatchers.
  3. **Protocol-state semantics:** Represents handshake phase/cursor enums, peer-authentication verdicts, encryption/key-activation flags, or negotiation/message-order flags.
- **Explicit Exclusion Criteria** (placed in `rejected`):
  - Buffers, cursors, and lengths (`buf`, `len`, `offset`),
  - Byte/packet/message sequence counters (`seq`, `counter`, `msgsReceived` when non-bounded),
  - Last-error or alert status registers (`error`, `alert`),
  - Per-message scratch variables, IVs, nonces, and raw cryptographic key material.
- **Ambiguity Handling:** Fields whose control-flow role cannot be resolved from the provided slice are placed in `v_und` for downstream dynamic verification rather than guessed.
- **Multi-Repeat Majority Voting & Stability Measurement:** `StateVariableSelector` invokes the LLM `repeats` times (default `repeats=3`, temperature `0.0` when supported by backend), retains fields selected in at least `ceil(repeats / 2)` runs, and logs pairwise Jaccard similarity across repeats plus `prompt_hash` (SHA-256 prefix of canonical payload) and pinned model ID.

### Stage 3: Dynamic Happy-Flow & Causal Write-Back Filtering (`VStateVerifier`)
- Replays nominal handshake flows to classify each candidate into:
  - `causal` (retained in $V_{\text{state}}$): changes during protocol progress and mutating it alters observable next-step behavior,
  - `counter-like` (excluded from $V_{\text{state}}$): monotonically increments with message count / unbounded cardinality (also protected by `abstract_state_value(..., k_cap)` in `src/refinefsm/paper/abstraction.py`),
  - `dormant` / `no-effect` / `read-only` (classified into $V_{\text{non}}$ or $V_{\text{und}}$).

## 2. Empirical Reproducibility & Non-LLM Baseline Evidence

- **Saved Live LLM Run (`saved_llm_runs/wolfssl_tls12_glm51_selection.json`):**
  - Model: `glm-5.1` (`repeats=3`, `prompt_hash="009ec77c0dbc535e"`).
  - Pairwise Jaccard across 3 repeats: `[0.6429, 0.3421, 0.3659]` (mean `0.4503`), highlighting why majority voting + Stage 3 causal write-back verification is essential to filter run-to-run LLM variance.
  - Note on live re-querying during revision: The previously provisioned Zhipu Anthropic-compatible token returned HTTP 401 (`authentication failed`) during revision experiments; rather than fabricating LLM calls, we report the preserved live `glm-5.1` logs alongside deterministic non-LLM baselines across 10 real C codebases and downstream $V_{\text{state}}$ perturbation ablations (`+FP` / `-FN`).
- **Observed Value-Domain Finiteness (`observed_value_domains.json`):**
  - Across all 6 decoded C protocol stacks (`wolfSSL` TLS 1.2 & TLS 1.3, `OpenSSL` TLS 1.2, `GnuTLS` TLS 1.2, `s2n-tls` TLS 1.2, `libssh` SSH-2; 32 monitored variables total), every monitored protocol-progress variable has observed cardinality $|\text{Dom}_{\text{obs}}(v)| \in [1, 6]$ with global empirical maximum $k_{\max} = 6$.
  - Explicit bounded abstraction `abstract_state_value(var, val, k_cap)` with `OVERFLOW_BUCKET` (`src/refinefsm/paper/abstraction.py`) formally guarantees finiteness of $\text{Dom}(V_{\text{state}})$ even if an unpredicted counter variable is instrumented.
