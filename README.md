# RefineFSM: Protocol State Machine Learning via Alphabet Representatives

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Public artifact, verification suite, and supplementary datasets for the manuscript:
**"RefineFSM: Protocol State Machine Learning via Alphabet Representatives"** (*Computers, Materials & Continua*, Manuscript #97068).

---

## Repository Layout

```text
RefineFSM/
├── Supplementary_Materials.pdf       # Compiled 9-page Supplementary Materials (Sections S1-S3, Tables S1-S11)
├── src/refinefsm/                    # Core RefineFSM implementation
│   ├── paper/
│   │   ├── smv_export.py             # Formal Mealy -> Kripke NuSMV exporter (past O + pure-future weak-until + history monitor)
│   │   ├── alphabuild.py             # Algorithm 1: AlphabetBuilder + single-field & budgeted pairwise Isolate fallback
│   │   ├── abstraction.py            # Explicit bounded state-value abstraction (abstract_state_value, OVERFLOW_BUCKET)
│   │   ├── statevars.py              # Stage 1 V_state extraction, LLM selection, majority vote & causal write-back
│   │   ├── learn.py                  # Grey-box PaperLStar (joint I/O + V_state observation table)
│   │   ├── compliance.py             # Single-step RFC field-constraint checking (R_RFC)
│   │   └── campaign.py               # End-to-end target campaign orchestrator
│   ├── llm_auditor.py                # Verbatim LLM prompt templates & closed-world JSON contract
│   └── counterexample.py             # Explicit-state BFS checker & legacy STS SMV export
├── smv_models/                       # Exported Kripke .smv models + NuSMV 2.6.0 unbounded BDD verification logs
│   ├── verify_all_smv.py             # Standalone real-NuSMV verification runner (asserts past == future == monitor)
│   ├── nusmv_real_results.json       # Complete NuSMV 2.6.0 BDD verification summary across all models
│   ├── *.smv / *.smv.nusmv.log       # 32 learned protocol Kripke models + 2 wolfSSL 5.1.1 models + real NuSMV logs
│   └── legacy_eight_pin/             # 8 legacy STS .smv models verified in real NuSMV 2.6.0
├── prompts/                          # Reproducible LLM V_state selection artifacts & non-LLM baselines
│   ├── system_prompt.txt             # Verbatim system prompt
│   ├── select_state_variables_prompt.txt # Verbatim V_state selection prompt
│   ├── select_state_variables_schema.json # Strict JSON Schema for LLM output
│   ├── all_prompt_templates.json     # All prompt templates used in RefineFSM
│   ├── filtering_criteria.md         # Explicit inclusion/exclusion criteria & majority-vote + write-back protocol
│   ├── saved_llm_runs/               # Preserved live glm-5.1 3-repeat selection output & funnel
│   ├── eval_vstate_baselines.py      # Deterministic non-LLM V_state baselines across 10 real C codebases
│   ├── vstate_baselines_results.json # Verified Precision/Recall/F1 for Regex, AST-Disp, AST+Filter
│   └── observed_value_domains.json   # Empirical |Dom_obs(v)| across 32 monitored variables (global max k = 6)
├── findings/                         # Complete compliance findings traceability & CVE disclosure timeline
│   ├── findings_47.csv               # 47-row traceability matrix (Manuscript Table 4, Appendix Table A1, Supplementary Tables S9-S11)
│   └── cve_2026_59993_timeline.md    # Verified UTC disclosure & patch timeline for CVE-2026-59993 (GHSA-2xcv-h2pg-m99c)
├── experiments/                      # Supplementary revision experiments & reproducers
│   ├── wolfssl_cve_2022_25638/       # End-to-end wolfSSL 5.1.1 (CVE-2022-25638) vs PR #4813 control reproducer & logs
│   ├── baselines_and_variance/       # Black-Box L* (de Ruiter-Poll / Fiterau-Brostean), StateInspector, StateAFL, SGFuzz, 5-seed variance, V_state perturbation ablation
│   └── fork_and_multifield/          # fork() vs replay C microbenchmark, probe termination rates, 10-codebase multi-field AST guard analysis
├── configs/                          # RFC single-step rule packs & target configurations
├── schemas/                          # JSON schemas for audit records
├── targets/                          # Self-contained toy TLS/SSH targets for fast unit testing
├── scripts/                          # SMV export/check drivers and target adapters
└── tests/                            # 34 self-contained unit test suites (364 tests, 0 failures)
```

---

## Quick Verification (Zero External Services Required)

### 1. Run the Complete Unit Test Suite (364 tests)
```bash
PYTHONPATH=src:targets/demo_toyfields python3 -m unittest discover -s tests
```
On Windows PowerShell:
```powershell
$env:PYTHONPATH="src;targets\demo_toyfields"
python -m unittest discover -s tests
```
Covers Mealy-to-Kripke SMV export (`test_paper_smv_export.py`), budgeted pairwise `Isolate` (`test_pairwise_isolate.py`), bounded state abstraction (`test_state_abstraction.py`), grey-box L* learning, compliance checking, and SMV grammar checks.

### 2. Re-Run Real NuSMV 2.6.0 Unbounded BDD Verification
Install [NuSMV 2.6.0](https://nusmv.fbk.eu/) (standard unbounded BDD `check_ltlspec`, **not** BMC), then run:
```bash
python3 smv_models/verify_all_smv.py --nusmv-bin /path/to/NuSMV
```
This verifies:
- All **32 learned Kripke `.smv` models** (OpenSSL, wolfSSL TLS 1.2/1.3/PHA, GnuTLS, s2n-tls, OpenSSH, libssh, Dropbear, libssh2, AsyncSSH) parse and verify cleanly (`rc=0`), with **100% verdict equivalence** across past-time `O`, pure-future weak-until `W`, and history-monitor encodings.
- All **8 legacy STS `.smv` models** (`smv_models/legacy_eight_pin/`) parse and compute reachable states cleanly (`rc=0`).
- Both **wolfSSL 5.1.1 `.smv` models** (`experiments/wolfssl_cve_2022_25638/`): unmodified wolfSSL 5.1.1 violates `phi_cve_2022_25638` (**FALSE**, both past-time and pure-future forms identical, yielding counterexample `clienthello_13 -> client_cert_rsa -> r000_cv_unmatched_rsapss_sig_algo_03ff`), while the PR #4813 patched control satisfies `phi_cve_2022_25638` (**TRUE**).

### 3. Reproduce End-to-End wolfSSL 5.1.1 (`CVE-2022-25638`) Conformance Recovery
```bash
bash experiments/wolfssl_cve_2022_25638/build_wolfssl_511.sh /tmp/wolfssl_511_repro
python3 experiments/wolfssl_cve_2022_25638/run_wolfssl_511_conformance.py \
    --work /tmp/wolfssl_511_repro \
    --out experiments/wolfssl_cve_2022_25638/results \
    --nusmv-bin /path/to/NuSMV
```
Certificates are generated dynamically at runtime in `/tmp/wolfssl_511_repro/fresh_certs/` (no private keys are committed to this repository).

### 4. Inspect Key Revision Datasets
- **Compiled Supplementary Materials:** `Supplementary_Materials.pdf` (Sections S1-S3, Tables S1-S11).
- **47-Item Findings Traceability Matrix:** `findings/findings_47.csv` (100% aligned with Manuscript Table 4, Appendix Table A1, and Supplementary Tables S9-S11: 26 R_RFC + 21 Temporal = 47 total; 31 Confirmed incl. 24 Fixed; 16 Reported).
- **CVE-2026-59993 Timeline:** `findings/cve_2026_59993_timeline.md`.
- **LLM Prompts, Schema, Non-LLM Baselines & Value Domains:** `prompts/`.
- **Classical Automata Baselines, External Fuzzers/Learners, 5-Seed Variance & V_state Perturbation:** `experiments/baselines_and_variance/`.
- **`fork()` vs Replay Cost, Probe Termination Fraction & Multi-Field AST Guard Analysis:** `experiments/fork_and_multifield/`.

---

## Citation

If you use RefineFSM or these artifacts, please cite our CMC manuscript:
> M. Ju, X. Chen, X. Zhang, M. Zhu, G. Zhang, D. Zhao, and C. Gu, "RefineFSM: Protocol State Machine Learning via Alphabet Representatives," *Computers, Materials & Continua*, 2026.
