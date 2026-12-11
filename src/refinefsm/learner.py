"""Active L* learning of the control-flow state machine, with an
instrumentation-guided alphabet abstraction (the paper's core mechanism).

The learner treats the SUL (system under learning) as a Mealy machine:
membership queries drive SEQUENCES of abstract symbols through the real
adapter harness and record the per-step outcome dicts. The alphabet is
not fixed. Every concrete symbol carries a TWO-LEVEL BRANCH FINGERPRINT
obtained under instrumentation, and ``refine_abstraction`` merges/splits
classes on those fingerprints before each hypothesis is emitted:

- ``full``: the run-length-compacted line-id sequence of the whole
  filtered trace - AFL-style coverage in spirit but ORDER-SENSITIVE
  (an edge bitmap loses order; a sequence hash keeps it);
- ``key``: the BARRIER level - the outcome emitter UNION the
  subsequence restricted to the LLM-identified KEY positions (auth /
  access-control / privilege points). The barrier is a lattice:
  emitter < key < full, each level only refining the one below. A
  pair that behaves differently at security-relevant positions never
  merges; a key-empty pair with different emitters never merges
  either (a crash before every marked line, a refused selection, a
  dispatch to nowhere - found on the paramiko matrix). The emitter is
  free, exact, and compaction-proof: it is the degenerate
  fingerprint.

"Same logical branch, only different returned data" therefore collapses
into one abstract symbol, and the learned state count tracks real
control-flow branches instead of the alphabet's cartesian product. When
later evidence shows a merged pair disagreeing, the pair is SPLIT
(counterexample-guided refinement; teacher entry point:
``apply_counterexample``) and the table relearned - the classic local
merge-plus-refinement semantics (Alur/Howar-style alphabet abstraction).

Equivalence queries are teacher-driven (decision recorded 2026-10-11):
the caller supplies counterexamples from the LLM audit of fixed code
fragments and the excerpt-driven property checks; the learner consumes
them. The hypothesis itself is emitted closed, consistent, and
MINIMIZED (partition refinement on the Mealy machine), so the reported
state count is the branch count, not an L*-table artifact.

The default fingerprint (no tracer) is the outcome ``out`` key - the
zero-cost adapter-discipline shortcut. Inject ``tracer=line_capture(..)``
for real line-level instrumentation.

This module is self-contained: no pipeline imports. The SUL is injected
duck-typed: ``run_sequence(list_of_symbols) -> list_of_outcome_dicts``
plus ``symbol_fingerprint(symbol) -> (key, full)``.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import multiprocessing
import os
import signal
import sys
import threading
import zlib
from bisect import bisect_right
from typing import Callable, Dict, List, Tuple


def _stable(value) -> str:
    return repr(sorted((k, v) for k, v in value.items()))


# -- parallel membership prefetch (opt-in) ------------------------------
#
# The closure/consistency sweeps query table cells that are MUTUALLY
# INDEPENDENT - each is one fresh-session run_sequence - so a pool of
# SUL clones can fill the memo in parallel with zero semantic change
# (the SUL contract is one fresh session per run_sequence; a
# deterministic SUL answers identically wherever a cell is computed).
# Pool workers get their own SUL from the factory the CALLER passes;
# fork-context only (WSL/Linux), tasks are plain symbol-name lists.

_POOL_SUL = None


def _pool_worker_init(factory):
    global _POOL_SUL
    _POOL_SUL = factory()


def _pool_worker_run(seq):
    obs = _POOL_SUL.run_sequence(list(seq))
    return _stable(obs[-1]) if obs else "None"


def _rle(ids) -> Tuple[str, ...]:
    """Run-length-compact a line-id sequence: collapse consecutive
    duplicates. Loop trip counts must not distinguish branches."""
    out: List[str] = []
    for i in ids:
        if not out or out[-1] != i:
            out.append(i)
    return tuple(out)


def _collapse_periods(seq: Tuple[str, ...]) -> Tuple[str, ...]:
    """Collapse adjacent repeated PERIOD blocks in a run-head sequence
    (apply AFTER ``_rle``). A loop body of one line already collapses
    under ``_rle``; a body of two ALTERNATING lines defeats it - ABAB
    has no consecutive duplicates, so every loop trip count becomes
    its own sequence (paramiko's ``_parse_ext_info``:
    ``name = msg.get_text(); value = msg.get_string()``, the
    count-family artifact). Collapse every maximal run of an
    immediately-repeated block to one copy: (AB)^k -> AB for every
    block length and k >= 2. A branch difference inside the loop
    changes the block, so genuine divergences stay distinct.

    Candidate periods are INDEXED, not scanned: a period p requires
    seq[i+p] == seq[i], so only the positions where the current value
    recurs are tried, compared element-wise with short circuit and no
    intermediate slices. The naive upward scan (every p, each probe
    allocating a p-length slice) is quadratic-with-allocation and was
    found live by the remedy's own verification: the real count family
    includes count=66051, a ~132k-element post-RLE sequence on which
    the scan allocates ~65k-length tuples per position - minutes to
    hours per fingerprint. The indexed form collapses that same
    sequence in linear-ish time (inside the run the first candidate
    p=2 verifies immediately; at aperiodic positions the value ahead
    typically never recurs, so there are no candidates at all)."""
    out: List[str] = []
    i, n = 0, len(seq)
    pos: Dict[str, List[int]] = {}
    for idx, v in enumerate(seq):
        pos.setdefault(v, []).append(idx)
    while i < n:
        period = None
        max_p = (n - i) // 2
        cand = pos[seq[i]]
        lo = bisect_right(cand, i)
        for ci in range(lo, len(cand)):
            p = cand[ci] - i
            if p > max_p:
                break
            if all(seq[i + k] == seq[i + p + k] for k in range(p)):
                period = p
                break
        if period is None:
            out.append(seq[i])
            i += 1
            continue
        block = seq[i:i + period]
        i += period
        while seq[i:i + period] == block:
            i += period
        out.extend(block)
    return tuple(out)


class TraceBudgetExceeded(BaseException):
    """A single dispatch blew the observation budget (wall clock).

    Raised by the SIGALRM watchdog in SulAdapter, not by the SUL.
    Real protocol code trusts wire-supplied COUNTS: paramiko's
    ``_parse_ext_info`` is ``for _ in range(msg.get_int())``, so a
    mutated first body field runs tens of millions of parser
    iterations (16.7M under mangle=head+1, 4.29B under mangle=ff),
    and under sys.settrace every iteration emits ~10 line events -
    one traced run retained gigabytes of (filename, lineno) tuples
    and OOM-killed the paramiko A/B (31.9 GB anon-rss; isolated to
    a single symbol by the loud-fp probe, stack-dumped inside
    message.get_bytes). A trace callback cannot raise usefully (an
    error there only unsets the tracer), so the only preemption
    point between bytecodes is a signal. BaseException deliberately:
    the crash-squashing ``_safe`` wrapper around every handle call
    must not swallow it - budget exhaustion is an observation-
    control event, not a handler defect. SulAdapter converts it to
    the deterministic ``budget_exceeded`` outcome / canonical
    fingerprint: a symbol whose behavior is beyond budget is its
    own class, observed as "beyond budget" and nothing more (the
    timeout bucket of trace-guided learning)."""


_BUDGET_SIGNALS = hasattr(signal, "SIGALRM")  # POSIX, main thread only
_BUDGET_KEY = ("out:budget_exceeded",)
_BUDGET_FULL = ("budget-exceeded",)


class _DispatchBudget:
    """Arm a per-dispatch wall-clock watchdog (context manager).

    ``seconds`` of 0/None, a platform without SIGALRM, or a non-main
    thread disarms (no-op). The previous SIGALRM handler is restored
    on exit so the watchdog never leaks into caller code."""

    def __init__(self, seconds):
        self._seconds = seconds
        self._armed = False

    def __enter__(self):
        if self._seconds and _BUDGET_SIGNALS \
                and threading.current_thread() is threading.main_thread():
            self._prev = signal.signal(signal.SIGALRM, self._fire)
            signal.setitimer(signal.ITIMER_REAL, self._seconds)
            self._armed = True
        return self

    def _fire(self, signum, frame):
        raise TraceBudgetExceeded(
            f"dispatch exceeded {self._seconds}s observation budget")

    def __exit__(self, *exc):
        if self._armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self._prev)
        return False


def line_capture(only_files=None, only_functions=None, skip_functions=None,
                 max_events=2_000_000):
    """AFL-style line tracer factory for ``sys.settrace``.

    ``line_capture(only_files=[..], only_functions=[..])`` returns a
    factory; calling it with a list returns a settrace callback that
    appends ``(filename, lineno)`` for every executed line INSIDE the
    restricted scope (file-name suffix match and/or function-name
    match) and ignores everything else. At least one restriction is
    required - unrestricted tracing would drown in interpreter frames.

    ``skip_functions`` names PLUMBING functions to exclude even when
    their file is in scope (e.g. the adapter transport's ``recv``):
    plumbing line trip counts scale with payload LENGTH - data, not
    branch - and interleaved trips defeat the RLE compaction, so two
    same-branch/different-length inputs would fingerprint apart. Found
    on the msgsock pilot: an empty appdata record issued one recv call
    fewer than a 4-byte one and wrongly stayed its own class.

    The factory shape (not the callback itself) is what SulAdapter
    stores, so one adapter can produce a fresh capture list per query.

    ``max_events`` is the memory backstop for COUNT-FIELD LIES: a
    wire-supplied loop count (see TraceBudgetExceeded) can emit line
    events far faster than any wall-clock watchdog frees them. Once
    the capture list holds ``max_events`` entries the tracer stops
    appending (and declines to trace further frames); the loop keeps
    running until the watchdog kills it. The cap alone never changes
    a fingerprint - only the wall-clock budget decides the signature
    - it only bounds transient memory.
    """
    files = tuple(only_files or ())
    funcs = tuple(only_functions or ())
    skip = tuple(skip_functions or ())
    if not files and not funcs:
        raise ValueError(
            "line_capture needs a scope: give only_files and/or "
            "only_functions (unrestricted tracing is never wanted)")

    def make(lines: List[Tuple[str, int]]):
        def _trace_calls(frame, event, arg):
            if event != "call":
                return _trace_calls
            if len(lines) >= max_events:
                return None
            code = frame.f_code
            if code.co_name in skip:
                return None
            if funcs and code.co_name not in funcs:
                return None
            if files and not any(code.co_filename.endswith(f)
                                 for f in files):
                return None

            def _trace_lines(frame, event, arg):
                if event == "line":
                    if len(lines) < max_events:
                        lines.append((frame.f_code.co_filename,
                                      frame.f_lineno))
                    else:
                        return None  # capped: stop tracing this frame
                return _trace_lines

            return _trace_lines

        return _trace_calls

    return make


class SulAdapter:
    """Membership-query backend: runs a symbol SEQUENCE through the real
    adapter harness and returns the per-step observations.

    ``run_sequence`` drives ``harness`` with ``encode(symbol)`` per step on
    a fresh or persistent connection (the adapter decides - the harness's
    own state semantics apply); returns a list of outcome dicts, one per
    step (the last step's outcome is the Mealy transition's output).

    ``symbol_fingerprint`` runs ONE symbol (fresh harness) and returns the
    two-level coverage signature (key, full) - see the module docstring.
    ``tracer`` is a ``line_capture``-style factory: given a list it
    returns a ``sys.settrace`` callback; the adapter installs it around
    the handle call and compacts the captured (filename, lineno) stream
    into the (key, full) id sequences itself. ``key_lines`` holds ints
    (match any file's lineno) or "file:line" strings (exact id match).

    Default (no tracer): the outcome ``out`` key as a degenerate one-
    element signature (the adapter-discipline shortcut).

    ``budget_seconds`` bounds EVERY dispatch (membership-query step,
    fingerprint prefix step, traced run) by wall clock: a mutated
    wire COUNT can turn one handler call into tens of millions of
    parser iterations (see TraceBudgetExceeded). A killed dispatch
    becomes the deterministic ``budget_exceeded`` outcome / canonical
    fingerprint - one class, observed as "beyond budget" - instead
    of an OOM. 0/None disarms."""

    def __init__(self, harness_factory: Callable[[], object],
                 encode: Callable[[str, dict], bytes],
                 handle: Callable[[object, bytes], dict],
                 symbols: Dict[str, dict],
                 tracer: Callable[[List[Tuple[str, int]]], object] = None,
                 key_lines=None,
                 full_mode: str = "sequence",
                 budget_seconds: float = 5.0):
        self.harness_factory = harness_factory
        self.encode = encode
        self.handle = handle
        self.symbols = dict(symbols)
        self._tracer = tracer
        self._key_lines = set(key_lines or ())
        self._key_ints = {k for k in self._key_lines if isinstance(k, int)}
        self._key_ids = {k for k in self._key_lines if isinstance(k, str)}
        # how the ``full`` level is summarized: "sequence" = order-
        # sensitive RLE line sequence (exact); "loops" = the same,
        # then adjacent repeated PERIOD blocks collapsed ((AB)^k ->
        # AB - a loop body of alternating lines defeats plain RLE and
        # turns a trusted COUNT into a class axis); "set" =
        # covered-line set (order-insensitive); "hash:N" = covered-
        # line set hashed into N buckets (the AFL-bitmap reality:
        # LOSSY, collides). The key
        # level stays exact in every mode - under lossy compaction it is
        # the merge barrier that keeps security-relevant differences
        # from being collapsed by a collision.
        if full_mode not in ("sequence", "set", "loops") \
                and not full_mode.startswith("hash:"):
            raise ValueError(f"unknown full_mode: {full_mode!r}")
        self._full_mode = full_mode
        self._budget_seconds = budget_seconds

    def _budgeted(self, harness, symbol: str):
        """One dispatch under the observation budget; a budget kill
        maps to the budget OUTCOME (``symbol_fingerprint`` instead
        canonicalizes to the budget SIGNATURE, where a partial trace
        must not leak: the truncation phase inside a count loop is
        wall-clock-dependent, so a partial capture would fingerprint
        nondeterministically)."""
        with _DispatchBudget(self._budget_seconds):
            try:
                return self.handle(
                    harness, self.encode(symbol, self.symbols[symbol]))
            except TraceBudgetExceeded:
                return {"out": "budget_exceeded"}

    def run_sequence(self, seq: List[str]) -> List[dict]:
        harness = self.harness_factory()
        return [self._budgeted(harness, s) for s in seq]

    def symbol_fingerprint(self, symbol: str,
                           prefix: List[str] = None
                           ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """Fingerprint ``symbol`` AFTER running ``prefix`` (a list of
        symbol names) on ONE harness - the state-dependent view. Only the
        ``symbol`` step is traced; the prefix steps run untraced so the
        capture shows the symbol's branch FROM that state, not the
        prefix's own lines."""
        prefix = list(prefix or ())
        if self._tracer is None:
            harness = self.harness_factory()
            for s in prefix:
                self._budgeted(harness, s)
            obs = self._budgeted(harness, symbol)
            if obs.get("out") == "budget_exceeded":
                return _BUDGET_KEY, _BUDGET_FULL
            out = obs.get("out") if isinstance(obs, dict) else str(obs)
            return (f"out:{out}",), (f"out:{out}",)
        harness = self.harness_factory()
        for s in prefix:
            self._budgeted(harness, s)
        raw: List[Tuple[str, int]] = []
        sys.settrace(self._tracer(raw))
        try:
            with _DispatchBudget(self._budget_seconds):
                obs = self.handle(
                    harness, self.encode(symbol, self.symbols[symbol]))
        except TraceBudgetExceeded:
            return _BUDGET_KEY, _BUDGET_FULL
        finally:
            sys.settrace(None)
        ids = [(os.path.basename(fn), ln) for fn, ln in raw]
        rendered = [f"{b}:{n}" for b, n in ids]
        if self._full_mode == "sequence":
            full = _rle(rendered)
        elif self._full_mode == "loops":
            # period-aware sequence: trip counts must not distinguish
            # branches even when the loop body alternates lines
            full = _collapse_periods(_rle(rendered))
        else:
            covered = tuple(sorted(set(rendered)))
            if not covered:
                # empty evidence must never merge: an unrestricted/
                # misconfigured scope would collapse every symbol
                covered = ("no-trace",)
            if self._full_mode == "set":
                full = covered
            else:  # hash:N - deliberate, tunable loss
                # zlib.crc32, NOT built-in hash(): hash() salts strings
                # per process, so cross-process runs (one python process
                # per pilot run) would collide differently every time
                n = int(self._full_mode.split(":", 1)[1])
                full = (str(zlib.crc32("|".join(covered).encode()) % n),)
        if not full:
            # empty evidence must never merge: an unrestricted/misconfigured
            # scope would otherwise collapse every symbol into one class
            full = ("no-trace",)
        key = _rle(fid for (b, n), fid in zip(ids, rendered)
                   if n in self._key_ints or fid in self._key_ids)
        # the barrier level is the LATTICE below full: the outcome
        # emitter (free, exact, compaction-proof - the degenerate
        # fingerprint) UNION the key lines. Same-emitter/different-
        # branch pairs fall to the key lines; key-empty/different-
        # emitter symbols (a crash before every marked line, a refused
        # selection, a dispatch to nowhere) fall to the emitter - the
        # paramiko hash:1 residual, closed.
        out = obs.get("out") if isinstance(obs, dict) else str(obs)
        return (f"out:{out}",) + key, full


class AlphabetAbstraction:
    """symbol -> class mapping with local (evidence-so-far) merging and
    counterexample-driven splitting.

    A class id is the merged alphabet symbol the L* table sees. Merging:
    two symbols join a class when their fingerprints agree. Splitting: a
    counterexample names a class whose members disagreed - promote one
    member to a new class and relearn."""

    def __init__(self, symbols: List[str]):
        self.symbol_class: Dict[str, str] = {s: s for s in symbols}
        self.class_members: Dict[str, List[str]] = {s: [s] for s in symbols}

    def class_of(self, symbol: str) -> str:
        return self.symbol_class[symbol]

    def members(self, class_id: str) -> List[str]:
        return self.class_members[class_id]

    def merge(self, a: str, b: str) -> str:
        ca, cb = self.symbol_class[a], self.symbol_class[b]
        if ca == cb:
            return ca
        keep, gone = sorted((ca, cb))[0], sorted((ca, cb))[1]
        for s in self.class_members.pop(gone):
            self.symbol_class[s] = keep
            self.class_members[keep].append(s)
        return keep

    def split(self, class_id: str, member: str) -> str:
        members = self.class_members[class_id]
        if member not in members or len(members) == 1:
            return class_id
        members.remove(member)
        new_id = f"{class_id}/{member}"
        self.symbol_class[member] = new_id
        self.class_members[new_id] = [member]
        return new_id

    @property
    def classes(self) -> List[str]:
        return sorted(self.class_members)


class _GuidedConsistencyRestart(Exception):
    """A one-step successor exposed a suffix missing from guided Pi."""


class _LearnerBudgetExceeded(Exception):
    """Internal control flow: an explicit observation budget is exhausted."""

    def __init__(self, phase, runs, limit):
        super().__init__(f"{phase}: run budget {runs}/{limit} exhausted")
        self.phase = phase
        self.runs = runs
        self.limit = limit


class _LearnerRoundExceeded(Exception):
    """Internal control flow: an explicit hypothesis-round budget ended."""

    def __init__(self, phase, rounds, limit):
        super().__init__(f"{phase}: round budget {rounds}/{limit} exhausted")
        self.phase = phase
        self.rounds = rounds
        self.limit = limit


class _GuidedNoProgress(Exception):
    """A guided witness cannot add any new behavioral information."""

    def __init__(self, witness):
        super().__init__("guided exploration repeated a no-op witness")
        self.witness = witness


class MealyLearner:
    """Angluin-style observation table for a Mealy machine over the
    abstract alphabet (classes). Membership queries go through the SUL;
    equivalence queries are supplied by the caller (teacher-driven).

    Rows S (access sequences over CLASS ids) and E (suffixes over CLASS
    ids, seeded with epsilon); T maps (prefix, suffix) to the STABLE
    form of the last step's outcome. Cells are computed lazily through
    the SUL; every abstract symbol is EXECUTED as its class's first
    member (the representative - splits exist exactly so a diverging
    member can become its own representative). The hypothesis is closed,
    consistent, and partition-refinement MINIMIZED before emission."""

    def __init__(self, sul, abstraction: AlphabetAbstraction,
                 context_depth: int = 1,
                 context_policy: str = "single",
                 sul_factory: Callable[[], object] = None,
                 pool_size: int = 0,
                 state_identity: str = "row",
                 seed_suffixes=None,
                 max_rounds: int = 64,
                 max_runs: int = None,
                 checkpoint_path: str = None,
                 repeat_ce_limit: int = 2):
        self.sul = sul
        self.abs = abstraction
        # STATE PARTITION CRITERION:
        # "row" = the historical Nerode table; "sigma" = the retired
        # snapshot-and-row conjunction, retained as an experimental
        # comparator; "snapshot_guided" = the campaign rule (behavior
        # decides, snapshots nominate); "paper" = paper_zh.tex §5.3:
        # E0 = {epsilon} U Sigma, every cell is the full (out, err, var)
        # trajectory of the suffix, and the epsilon cell carries
        # sigma(prefix) (Eq. 1's snapshot conjunct).  Paper mode never
        # fingerprint-merges or minimizes: Eq. 1 makes sigma-distinct
        # states distinct and keeps every representative symbol.
        if state_identity not in ("row", "sigma", "snapshot_guided",
                                  "paper"):
            raise ValueError(f"unknown state_identity {state_identity!r}")
        self._state_identity = state_identity
        # the recorded pi_q suffixes (concrete symbol tuples from the
        # convergence report's phases) - E for the sigma conjunction
        self._seed_E = [tuple(e) for e in (seed_suffixes or [])]
        self._sigma_cache: Dict[Tuple[str, ...],
                                Tuple[str, str]] = {}
        # external-channel row cells for the conjunction (out/err
        # only - the var channel belongs to the sigma conjunct);
        # cleared together with _sigma_cache on class merges
        self._row_cache: Dict[Tuple[Tuple[str, ...],
                                    Tuple[str, ...]], str] = {}
        # Reverse-completeness evidence for snapshot_guided mode.
        # Entries are dicts with access prefixes s1/s2 and the first
        # discriminating suffix pi; snapshot_merges records proposals
        # that behavior explicitly declined to split.
        self._snapshot_collisions = []
        self._snapshot_merges = []
        # parallel membership prefetch (see _pool/_prefetch): factory
        # builds one SUL per pool worker; 0/None = fully sequential,
        # the historical path, byte-for-byte. Fork context only.
        self._sul_factory = sul_factory
        self._pool_size = int(pool_size)
        self._pool_obj = None
        self._prefetch_queries = 0
        # steps executed by pool workers (their sul.runs are invisible
        # to the parent) - scripts add this to the parent's runs for
        # the TRUE harness-execution volume in cost tables
        self._prefetch_runs = 0
        # fingerprint-origin depth (see _contexts): 1 = access sequences +
        # single-step prefixes; 2 adds every ordered PAIR of concrete
        # symbols. Cost grows as |symbols|^depth contexts x |symbols|
        # fingerprint runs - opt-in, and stateless SULs never need it.
        self._context_depth = max(1, int(context_depth))
        # WHERE fingerprints are taken from: "single" (default) adds a
        # single-step context for every concrete symbol (survives
        # representative execution); "access" uses the table's access
        # sequences ONLY - a context set that grows with the STATE count,
        # not the alphabet, so mutation-driven alphabet growth cannot
        # fragment the class partition (the generation loop on a
        # state-bearing SUL fixed-points only under "access"; hypothesis()
        # feeds the grown access sequences back into refinement under
        # this policy, so rep-reachable state splits are caught by
        # fingerprints; the member-reachable residual it still discloses
        # is the teacher's job - apply_counterexample).
        if context_policy not in ("single", "access"):
            raise ValueError(f"unknown context_policy {context_policy!r}")
        self._context_policy = context_policy
        self.S: List[Tuple[str, ...]] = [()]
        self.E: List[Tuple[str, ...]] = [()]
        self.T: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], str] = {}
        self._queries = 0
        self._fp_cache: Dict[Tuple[str, Tuple[str, ...]],
                             Tuple[Tuple[str, ...], Tuple[str, ...]]] = {}
        # teacher-separated symbol pairs: a counterexample OBSERVED a real
        # behavioral difference in context, so these must never share a
        # class again - fingerprint agreement cannot override it
        self._separated: set = set()
        # E suffixes the TEACHER pinned (counterexample tails): the
        # access-feedback relearn resets E, and these must survive it -
        # they are the only table evidence of member-reachable states
        self._e_pinned: List[Tuple[str, ...]] = []
        # v2 termination/accounting state.  ``max_runs`` counts SUL
        # transition steps (the C adapters' ``runs`` convention), including
        # pool-worker steps and any instrumented fingerprint runs exposed
        # through sul.runs.  It is cumulative across checkpoint/resume.
        # ``max_rounds`` counts every exploration/access-feedback attempt;
        # there is deliberately no unguarded "one last" exploration.
        if max_rounds is not None and int(max_rounds) < 1:
            raise ValueError("max_rounds must be positive or None")
        if max_runs is not None and int(max_runs) < 0:
            raise ValueError("max_runs must be non-negative or None")
        if int(repeat_ce_limit) < 2:
            raise ValueError("repeat_ce_limit must be at least two")
        self._max_rounds = (None if max_rounds is None else int(max_rounds))
        self._max_runs = None if max_runs is None else int(max_runs)
        self._checkpoint_path = checkpoint_path
        self._repeat_ce_limit = int(repeat_ce_limit)
        self._round = 0
        self._phase = "initialized"
        self._cost_runs = 0
        self._prefetch_runs_origin = 0
        current_runs = getattr(sul, "runs", 0)
        self._sul_runs_origin = (current_runs if isinstance(
            current_runs, (int, float)) else 0)
        self._last_hypothesis = None
        self._last_incomplete = None
        self.last_checkpoint = None
        self.last_counterexample = None
        self._ce_history: Dict[Tuple[Tuple[str, ...], str], int] = {}
        # Anti-loop history is per literal CE + output + CURRENT encoding +
        # partition.  A changed partition can expose another member of the
        # same literal CE, so literal-word history alone must never block it.
        self._ce_encoding_history = {}
        self._evidence_version = 0
        self._guided_witnesses = []
        self._guided_witness_keys = set()
        self._last_restart_witness = None
        self._resume_count = 0
        self._restore_caches_once = False

    # -- bounded observation and serializable checkpoints -----------------

    def _used_runs(self) -> int:
        """Best available TRUE SUL-step count, including fingerprint runs.

        Target adapters expose ``runs`` as a step counter.  Some tiny test
        doubles do not, so the direct-dispatch fallback counts len(seq).
        ``_cost_runs`` carries the saved total across resume; adapter and
        pool deltas since THIS continuation are added exactly once.
        """
        current = getattr(self.sul, "runs", None)
        pool_delta = max(0, self._prefetch_runs
                         - self._prefetch_runs_origin)
        if isinstance(current, (int, float)):
            return (self._cost_runs
                    + max(0, int(current - self._sul_runs_origin))
                    + pool_delta)
        return self._cost_runs + pool_delta

    def _check_run_budget(self, estimated: int = 0) -> None:
        if self._max_runs is None:
            return
        used = self._used_runs()
        if used + max(0, int(estimated)) > self._max_runs:
            raise _LearnerBudgetExceeded(
                self._phase, used, self._max_runs)

    def _run_sequence(self, seq):
        """One budget-checked fresh-session observation."""
        word = list(seq)
        self._check_run_budget(len(word))
        obs = self.sul.run_sequence(word)
        current = getattr(self.sul, "runs", None)
        if not isinstance(current, (int, float)):
            self._cost_runs += len(word)
        return obs

    def _consume_round(self, phase: str) -> None:
        self._phase = phase
        if self._max_rounds is not None and self._round >= self._max_rounds:
            raise _LearnerRoundExceeded(
                phase, self._round, self._max_rounds)
        self._round += 1
        self._check_run_budget()

    @staticmethod
    def _json_keys(items):
        return [
            [[list(key[0]), list(key[1])], value]
            for key, value in items
        ]

    @staticmethod
    def _hashable_json(value):
        if isinstance(value, list):
            return tuple(MealyLearner._hashable_json(v) for v in value)
        if isinstance(value, dict):
            return tuple(sorted((k, MealyLearner._hashable_json(v))
                                for k, v in value.items()))
        return value

    def checkpoint(self, path: str = None) -> dict:
        """Return (and optionally atomically write) resumable JSON state.

        No SUL, pool, file handle, or tracer is serialized.  Restoring uses a
        fresh SUL plus all learned alphabet/table/Pi/cache evidence; cached
        cells prevent the initial row skeleton and guided exploration from
        being paid for again.  Budgets and round counters are cumulative.
        """
        state = {
            "schema": "refinefsm.mealy-learner-checkpoint/v2",
            "config": {
                "context_depth": self._context_depth,
                "context_policy": self._context_policy,
                "state_identity": self._state_identity,
                "max_rounds": self._max_rounds,
                "max_runs": self._max_runs,
                "repeat_ce_limit": self._repeat_ce_limit,
            },
            "abstraction": {
                "symbol_class": dict(self.abs.symbol_class),
                "class_members": {c: list(ms) for c, ms
                                  in self.abs.class_members.items()},
            },
            "S": [list(s) for s in self.S],
            "E": [list(e) for e in self.E],
            "T": self._json_keys(self.T.items()),
            "seed_E": [list(e) for e in self._seed_E],
            "e_pinned": [list(e) for e in self._e_pinned],
            "separated": [sorted(pair) for pair in self._separated],
            "sigma_cache": [[list(s), list(v)]
                            for s, v in self._sigma_cache.items()],
            "row_cache": self._json_keys(self._row_cache.items()),
            "fp_cache": [[[member, list(ctx)],
                          [list(fp[0]), list(fp[1])]]
                         for (member, ctx), fp in self._fp_cache.items()],
            "queries": self._queries,
            "runs": self._used_runs(),
            "prefetch_queries": self._prefetch_queries,
            "prefetch_runs": self._prefetch_runs,
            "round": self._round,
            "phase": self._phase,
            "evidence_version": self._evidence_version,
            "ce_history": [[[list(word), output], count]
                           for (word, output), count
                           in self._ce_history.items()],
            "ce_encoding_history": [
                [[list(identity), output, list(encoded), partition], count]
                for (identity, output, encoded, partition), count
                in self._ce_encoding_history.items()],
            "guided_witnesses": copy.deepcopy(self._guided_witnesses),
            "guided_witness_keys": sorted(self._guided_witness_keys),
            "snapshot_collisions": copy.deepcopy(self._snapshot_collisions),
            "snapshot_merges": copy.deepcopy(self._snapshot_merges),
            "last_hypothesis": copy.deepcopy(self._last_hypothesis),
            "resume_count": self._resume_count,
        }
        self.last_checkpoint = state
        destination = path or self._checkpoint_path
        if destination:
            tmp = destination + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=1, sort_keys=True)
            os.replace(tmp, destination)
        return state

    @classmethod
    def from_checkpoint(cls, sul, state: dict, **overrides):
        """Restore a checkpoint on a fresh SUL; never replay from zero.

        ``max_runs`` and ``max_rounds`` overrides are TOTAL limits, not an
        additional allowance.  Thus resume after exhaustion must raise the
        relevant limit explicitly.  ``checkpoint_path`` may also be replaced.
        """
        if state.get("schema") != "refinefsm.mealy-learner-checkpoint/v2":
            raise ValueError("unsupported learner checkpoint schema")
        cfg = dict(state["config"])
        for key in ("max_rounds", "max_runs", "repeat_ce_limit"):
            if key in overrides:
                cfg[key] = overrides.pop(key)
        checkpoint_path = overrides.pop("checkpoint_path", None)
        if overrides:
            raise TypeError(f"unknown checkpoint overrides: {sorted(overrides)}")
        abstraction = AlphabetAbstraction(sorted(
            state["abstraction"]["symbol_class"]))
        abstraction.symbol_class = dict(
            state["abstraction"]["symbol_class"])
        abstraction.class_members = {c: list(ms) for c, ms in state[
            "abstraction"]["class_members"].items()}
        learner = cls(
            sul, abstraction,
            context_depth=cfg["context_depth"],
            context_policy=cfg["context_policy"],
            state_identity=cfg["state_identity"],
            max_rounds=cfg["max_rounds"], max_runs=cfg["max_runs"],
            checkpoint_path=checkpoint_path,
            repeat_ce_limit=cfg["repeat_ce_limit"])
        learner.S = [tuple(s) for s in state["S"]] or [()]
        learner.E = [tuple(e) for e in state["E"]] or [()]
        learner.T = {(tuple(k[0]), tuple(k[1])): v
                     for k, v in state["T"]}
        learner._seed_E = [tuple(e) for e in state["seed_E"]]
        learner._e_pinned = [tuple(e) for e in state["e_pinned"]]
        learner._separated = {frozenset(pair)
                              for pair in state["separated"]}
        learner._sigma_cache = {tuple(s): tuple(v)
                                for s, v in state["sigma_cache"]}
        learner._row_cache = {
            (tuple(k[0]), tuple(k[1])): v
            for k, v in state["row_cache"]}
        learner._fp_cache = {
            (key[0], tuple(key[1])): (
                tuple(cls._hashable_json(v) for v in fp[0]),
                tuple(cls._hashable_json(v) for v in fp[1]))
            for key, fp in state.get("fp_cache", [])}
        learner._queries = int(state["queries"])
        learner._cost_runs = int(state["runs"])
        learner._prefetch_queries = int(state.get("prefetch_queries", 0))
        learner._prefetch_runs = int(state.get("prefetch_runs", 0))
        learner._prefetch_runs_origin = learner._prefetch_runs
        learner._round = int(state["round"])
        learner._phase = state["phase"]
        learner._evidence_version = int(state.get("evidence_version", 0))
        learner._ce_history = {
            (tuple(key[0]), key[1]): int(count)
            for key, count in state.get("ce_history", [])}
        learner._ce_encoding_history = {
            (tuple(key[0]), key[1], tuple(key[2]), key[3]): int(count)
            for key, count in state.get("ce_encoding_history", [])}
        learner._guided_witnesses = copy.deepcopy(
            state.get("guided_witnesses", []))
        learner._guided_witness_keys = set(
            state.get("guided_witness_keys", []))
        learner._snapshot_collisions = copy.deepcopy(
            state.get("snapshot_collisions", []))
        learner._snapshot_merges = copy.deepcopy(
            state.get("snapshot_merges", []))
        learner._last_hypothesis = copy.deepcopy(
            state.get("last_hypothesis"))
        learner._resume_count = int(state.get("resume_count", 0)) + 1
        learner._restore_caches_once = True
        return learner

    def _pool(self):
        """Lazily fork the worker pool (once per learner)."""
        if self._pool_obj is None:
            import atexit
            ctx = multiprocessing.get_context("fork")
            self._pool_obj = ctx.Pool(
                self._pool_size,
                initializer=_pool_worker_init,
                initargs=(self._sul_factory,))
            atexit.register(self.close_pool)
        return self._pool_obj

    def close_pool(self):
        if self._pool_obj is not None:
            self._pool_obj.terminate()
            self._pool_obj = None

    def _prefetch(self, prefixes: List[Tuple[str, ...]]) -> None:
        """Batch-fill the memo for every uncached (prefix, suffix) cell
        of ``prefixes`` through the worker pool. Same keys, same
        seq construction, same _stable reduction as _output - the
        sequential path then runs entirely on memo hits.

        Wedge discipline (pool audit findings 10/11, both reproduced
        on 3.12.3): multiprocessing.Pool has NO BrokenProcessPool
        semantics - a worker hard-death (OOM) or an initializer
        failure makes .map block forever (the latter while spamming
        respawn tracebacks). map_async + a generous timeout converts
        both: wedge -> kill pool -> answer THIS batch through the
        parent SUL (identical fresh-session contract) -> pool off for
        the rest of the run; a task EXCEPTION still raises (the same
        failure the sequential path would hit at that cell)."""
        if not (self._sul_factory and self._pool_size > 1):
            return
        # A whole asynchronous batch cannot be preempted at a precise global
        # step boundary.  Explicitly budgeted runs therefore use the checked
        # sequential path; unbudgeted v1 callers retain pooled prefetch.
        if self._max_runs is not None:
            return
        batch = {}
        for p in prefixes:
            for e in self.E:
                k = (p, e)
                if k not in self.T:
                    batch[k] = [self._rep(c) for c in p + e]
        if not batch:
            return
        items = list(batch.items())
        seqs = [s for _, s in items]
        env_t = os.environ.get("LEARNER_POOL_TIMEOUT")
        timeout = (int(env_t) if env_t else
                   # generous: > 1 wave of slowest-case cells (a single
                   # cell is bounded by the ~15s read timeout)
                   60 * (1 + len(items) // self._pool_size))
        pooled = True
        try:
            res = self._pool().map_async(
                _pool_worker_run, seqs, chunksize=8).get(timeout=timeout)
        except multiprocessing.TimeoutError:
            print(f"  [pool wedged after {timeout}s - sequential "
                  f"fallback, {len(items)} cells, pooling disabled]",
                  flush=True)
            self.close_pool()
            self._pool_size = 0
            pooled = False
            res = []
            for s in seqs:
                obs = self._run_sequence(s)
                res.append(_stable(obs[-1]) if obs else "None")
        except BaseException:
            # initializer/task exception: identical to the sequential
            # failure at this cell - die loud, pool cleaned up
            self.close_pool()
            raise
        for (k, _), v in zip(items, res):
            self.T[k] = v
        # the report's query count must stay the TRUE volume
        self._queries += len(items)
        self._prefetch_queries += len(items)
        # runs accounting (pool audit finding 9): the workers' SULs
        # counted sum(len(seq)) steps in their own invisible counters;
        # report it so pooled cost tables are not silently fractional.
        # (fallback cells ran through the parent SUL and are counted
        # by its own runs already - no double count)
        if pooled:
            self._prefetch_runs += sum(len(s) for s in seqs)

    def _rep(self, class_id: str) -> str:
        if class_id in self.abs.class_members:
            return self.abs.class_members[class_id][0]
        return class_id  # already a concrete symbol (single-step contexts)

    def _executed_suffix(self, suffix: Tuple[str, ...]) -> Tuple[str, ...]:
        """Concrete word a suffix executes under the CURRENT partition.

        This distinguishes a genuinely member-level column from a concrete
        spelling that merely aliases an existing class column whose current
        representative is that same symbol.
        """
        return tuple(self._rep(x) for x in suffix)

    def _pin_suffix(self, suffix: Tuple[str, ...], *, guided=True):
        """Pin one non-empty suffix in E and snapshot Pi if non-redundant.

        Returns (added_E, added_Pi, aliased).  Semantic aliases are never
        appended again: repinning one cannot change a row or a hypothesis.
        """
        if not suffix:
            return False, False, True
        executed = self._executed_suffix(suffix)
        old_e = {self._executed_suffix(e) for e in self.E}
        old_pi = {self._executed_suffix(e) for e in self._seed_E}
        added_e = False
        added_pi = False
        e_alias = suffix in self.E or executed in old_e
        pi_alias = (self._state_identity == "snapshot_guided"
                    and (suffix in self._seed_E or executed in old_pi))
        if not e_alias:
            self.E.append(suffix)
            added_e = True
        if suffix not in self._e_pinned and executed not in {
                self._executed_suffix(e) for e in self._e_pinned}:
            self._e_pinned.append(suffix)
        if guided and self._state_identity == "snapshot_guided" \
                and not pi_alias:
            self._seed_E.append(suffix)
            added_pi = True
        return added_e, added_pi, e_alias or pi_alias

    def _pin_counterexample_suffixes(self, seq, *, include_full=True):
        added_e, added_pi, aliases = [], [], []
        # Full-CE columns are essential when every symbol is already a class
        # representative: there is no pair to split, so the CE word itself is
        # the only new member-level behavioral evidence available.
        for k in range(0 if include_full else 1, len(seq)):
            suffix = tuple(seq[k:])
            e_added, pi_added, aliased = self._pin_suffix(suffix)
            if e_added:
                added_e.append(suffix)
            if pi_added:
                added_pi.append(suffix)
            if aliased:
                aliases.append(suffix)
        return {"added_E": added_e, "added_Pi": added_pi,
                "semantic_aliases": aliases}

    def _paper_initial_sigma(self) -> str:
        """sigma of the fresh session; paper mode's epsilon column for s=()."""
        fn = getattr(self.sul, "initial_sigma", None)
        if callable(fn):
            return str(fn())
        obs = self._run_sequence([])
        last = obs[-1] if obs else {}
        return str(last.get("var", ""))

    @staticmethod
    def _paper_step(step) -> list:
        try:
            return sorted((k, v) for k, v in dict(step).items())
        except (TypeError, ValueError):
            return [("", str(step))]

    def _paper_cell(self, prefix: Tuple[str, ...],
                    suffix: Tuple[str, ...]) -> str:
        """Eq. 1 cell.

        - suffix == (): ``S:<sigma>`` (the snapshot conjunct);
        - otherwise the complete ``(out, err, var)`` trajectory of the
          suffix after ``prefix`` (the paper's `T~(s,e)` sequence).
        """
        key = (prefix, suffix)
        if key not in self.T:
            self._queries += 1
            if not prefix and not suffix:
                self.T[key] = "S:" + self._paper_initial_sigma()
            elif not suffix:
                obs = self._run_sequence(
                    [self._rep(c) for c in prefix])
                last = obs[-1] if obs else {}
                self.T[key] = "S:" + str(last.get("var", ""))
            else:
                obs = self._run_sequence(
                    [self._rep(c) for c in prefix + suffix])
                tail = obs[len(prefix):]
                self.T[key] = repr([self._paper_step(step)
                                    for step in tail])
        return self.T[key]

    def _output(self, prefix: Tuple[str, ...],
                suffix: Tuple[str, ...]) -> str:
        if self._state_identity == "paper":
            return self._paper_cell(prefix, suffix)
        key = (prefix, suffix)
        if key not in self.T:
            self._queries += 1
            seq = [self._rep(c) for c in prefix + suffix]
            obs = self._run_sequence(seq)
            self.T[key] = _stable(obs[-1]) if obs else "None"
        return self.T[key]

    def _row(self, prefix: Tuple[str, ...]) -> Tuple[str, ...]:
        return tuple(self._output(prefix, e) for e in self.E)

    def _seed_step_suffixes(self) -> None:
        """Classical Mealy L* requirement, found live on the OpenSSL
        1.2 cell: the table must compare IMMEDIATE outputs, so every
        class's single-step suffix (c,) belongs in E. E starts at {()}
        and otherwise only grows when a consistency check NEEDS a
        suffix - two states whose continuations agree on every grown
        suffix but whose output for some class differs then merge
        silently, and the emitted machine reports whichever access's
        output it kept (the accepted-renego transition was recorded as
        a silent err1 that way; conformance flagged 10 unresolvable
        CEs). Idempotent; _prune_stale drops ids deleted by later
        merges, and every hypothesis() pass re-seeds."""
        if self._state_identity == "paper" and () not in self.E:
            self.E.insert(0, ())
        for c in self.abs.classes:
            if (c,) not in self.E:
                self.E.append((c,))

    def _prune_stale(self) -> None:
        """Drop table entries whose elements reference class ids that no
        longer exist. Merges DELETE the absorbed id, and _consistent
        grows E with CLASS-level suffixes ((c,) + e), so a later merge
        strands them; _rep then passes the dead id through as a
        "concrete symbol" and the adapter KeyErrors (found live by the
        teacher-pass validation on the msgsock round-1 partition:
        hypothesis() after 84 applied counterexamples). S rows holding
        a dead id are dropped (closure regrows them); every entry made
        only of live ids or concrete symbols survives - the teacher's
        pinned concrete tails are stale-proof by construction."""
        live = set(self.abs.class_members) | set(self.abs.symbol_class)
        ok = lambda t: all(x in live for x in t)
        self.S = [s for s in self.S if ok(s)] or [()]
        self.E = [e for e in self.E if ok(e)]
        self.T = {k: v for k, v in self.T.items() if ok(k[0]) and ok(k[1])}

    # -- closed / consistent ----------------------------------------------

    def _closed(self) -> bool:
        rows = {self._row(s) for s in self.S}
        for s in self.S:
            for c in self.abs.classes:
                if self._row(s + (c,)) not in rows:
                    return False
        return True

    def make_closed(self) -> None:
        while True:
            self._prefetch([s + (c,) for s in self.S
                            for c in self.abs.classes] + self.S)
            rows = {self._row(s) for s in self.S}
            uncovered = None
            for s in self.S:
                for c in self.abs.classes:
                    if self._row(s + (c,)) not in rows:
                        uncovered = s + (c,)
                        break
                if uncovered is not None:
                    break
            if uncovered is None:
                return
            self.S.append(uncovered)

    def _consistent(self) -> bool:
        if not self.E:
            return True
        self._prefetch([s + (c,) for s in self.S
                        for c in self.abs.classes])
        by_row: Dict[Tuple[str, ...], Tuple[str, ...]] = {}
        for s in self.S:
            r = self._row(s)
            s0 = by_row.get(r)
            if s0 is None:
                by_row[r] = s
                continue
            for c in self.abs.classes:
                for e in self.E:
                    if self._output(s0 + (c,), e) != self._output(s + (c,), e):
                        suffix = (c,) + e
                        if suffix not in self.E:
                            self.E.append(suffix)
                            return False
        return True

    # -- minimization ------------------------------------------------------

    def _minimize(self, machine: Dict[str, Dict[str, Tuple[str, str]]]
                  ) -> Dict[str, str]:
        """Partition refinement on the raw row-states: states merge when
        their per-class (output, target-block) signatures coincide. This
        strips the L*-table artifacts (the epsilon-seed root row, one-row
        states) so the reported state count is the real branch count."""
        if not machine:
            return {}
        classes = sorted(next(iter(machine.values())))
        state_block = {}
        sig = {q: tuple(machine[q][c][0] for c in classes) for q in machine}
        blocks: Dict[tuple, str] = {}
        for q in sorted(machine):
            blocks.setdefault(sig[q], f"m{len(blocks)}")
            state_block[q] = blocks[sig[q]]
        while True:
            newsig = {q: tuple((machine[q][c][0],
                                state_block[machine[q][c][1]])
                               for c in classes) for q in machine}
            new_blocks: Dict[tuple, str] = {}
            new_state_block = {}
            for q in sorted(machine):
                new_blocks.setdefault(newsig[q], f"m{len(new_blocks)}")
                new_state_block[q] = new_blocks[newsig[q]]
            if new_state_block == state_block:
                return state_block
            state_block = new_state_block

    # -- hypothesis --------------------------------------------------------

    def _sigma_of(self, s: Tuple[str, ...]) -> Tuple[str, str]:
        """(sigma, edge-label) for access ``s`` under sigma identity:
        sigma = the var channel of the LAST outcome (WHICH variables it
        carries is the SUL's projection - the gated SUL pins the
        converged V_state offsets); the external output is an EDGE
        LABEL only - it never partitions states on its own (the row
        conjunct over _seed_E is what catches a same-sigma/different-
        futures residual)."""
        if s not in self._sigma_cache:
            obs = self._run_sequence([self._rep(c) for c in s])
            last = obs[-1] if obs else {}
            self._sigma_cache[s] = (str(last.get("var", "")),
                                    _stable(last))
            self._queries += 1
        return self._sigma_cache[s]

    def _ext_row(self, prefix: Tuple[str, ...],
                 suffix: Tuple[str, ...]) -> str:
        """External behavioral evidence for one prefix/suffix pair.

        The legacy ``sigma`` comparator keeps its final-observation
        cell for reproducibility. ``snapshot_guided`` instead stores
        the complete external response trajectory of the suffix, as
        required by Disc(s1,s2): two runs whose last outputs coincide
        but whose intermediate Alert/response sequences differ are
        behaviorally distinguishable. The var channel never enters a
        behavioral cell; it is used only for proposal/collision
        bookkeeping by the explorer.
        """
        key = (prefix, suffix)
        if key not in self._row_cache:
            self._queries += 1
            obs = self._run_sequence(
                [self._rep(c) for c in prefix + suffix])
            if self._state_identity == "snapshot_guided":
                tail = [{k: v for k, v in step.items() if k != "var"}
                        for step in obs[len(prefix):]]
                self._row_cache[key] = repr([
                    sorted((k, v) for k, v in step.items())
                    for step in tail])
            else:
                last = obs[-1] if obs else {}
                self._row_cache[key] = _stable(
                    {k: v for k, v in last.items() if k != "var"})
        return self._row_cache[key]

    def _sigma_explore(self) -> Tuple[
            Dict[str, Dict[str, Tuple[str, str]]],
            Dict[str, Tuple[str, ...]]]:
        """Explore snapshot-instrumented behavior.

        ``sigma`` preserves the old conjunction comparator. In the
        current ``snapshot_guided`` mode, external rows over seed_E
        are the state identity and sigma is only an explanatory
        proposal channel. Different snapshots with identical behavior
        merge; equal snapshots with different behavior split and emit
        an (s1,s2,pi) collision for another convergence round.
        """
        guided = self._state_identity == "snapshot_guided"
        sigma_index: Dict[str, List[str]] = {}
        row_index: Dict[Tuple[str, ...], List[str]] = {}
        state_rows: Dict[str, Tuple[str, ...]] = {}
        state_sigma: Dict[str, str] = {}
        access: Dict[str, Tuple[str, ...]] = {}
        machine: Dict[str, Dict[str, Tuple[str, str]]] = {}

        def rows_of(s: Tuple[str, ...]) -> Tuple[str, ...]:
            return tuple(self._ext_row(s, e) for e in self._seed_E)

        def rows_of_state(qid: str) -> Tuple[str, ...]:
            if state_rows[qid] is None:
                state_rows[qid] = rows_of(access[qid])
            return state_rows[qid]

        sig0, _ = self._sigma_of(())
        sigma_index[sig0] = ["q0"]
        state_sigma["q0"] = sig0
        state_rows["q0"] = rows_of(()) if guided else None
        if guided:
            row_index[state_rows["q0"]] = ["q0"]
        access["q0"] = ()
        frontier = ["q0"]
        while frontier:
            q = frontier.pop()
            s = access[q]
            for c in sorted(self.abs.classes):
                sig, label = self._sigma_of(s + (c,))
                if not sig:
                    raise ValueError(
                        "sigma identity: empty post-step snapshot for "
                        f"access {s + (c,)!r} - var projection/offsets "
                        "are wrong (would alias the initial state)")
                tgt = None
                cand_rows = None
                if guided:
                    cand_rows = rows_of(s + (c,))
                    matches = row_index.get(cand_rows, [])
                    if matches:
                        proposed = matches[0]
                        # L*-style consistency: equal rows over Pi are
                        # not enough when a one-step successor exposes
                        # a longer discriminating suffix. Grow Pi by
                        # that symbol + suffix and restart exploration
                        # instead of baking an inconsistent merge into
                        # the transition relation.
                        for d in sorted(self.abs.classes):
                            left = rows_of(s + (c, d))
                            right = rows_of(access[proposed] + (d,))
                            if left == right:
                                continue
                            pi = next((e for e, a, b in zip(
                                self._seed_E, left, right) if a != b), ())
                            if not pi:
                                continue  # an empty Pi observes nothing
                            suffix = (d,) + pi
                            witness = {
                                "kind": "successor_consistency",
                                "source_access": list(s),
                                "candidate_class": c,
                                "candidate_access": list(s + (c,)),
                                "one_step_class": d,
                                "proposed_access": list(access[proposed]),
                                "discriminating_suffix": list(suffix),
                                "candidate_cells": list(left),
                                "proposed_cells": list(right),
                            }
                            key = repr((witness["candidate_access"],
                                        witness["proposed_access"],
                                        witness["discriminating_suffix"],
                                        left, right))
                            added_e, added_pi, aliased = \
                                self._pin_suffix(suffix)
                            witness["added_E"] = added_e
                            witness["added_Pi"] = added_pi
                            witness["semantic_alias"] = aliased
                            witness["pi_noop"] = not added_pi
                            self._last_restart_witness = witness
                            if not added_pi or key in self._guided_witness_keys:
                                raise _GuidedNoProgress(witness)
                            self._guided_witness_keys.add(key)
                            raise _GuidedConsistencyRestart()
                        tgt = proposed
                        if state_sigma[tgt] != sig:
                            self._snapshot_merges.append({
                                "s1": list(access[tgt]),
                                "s2": list(s + (c,)),
                                "sigma1": state_sigma[tgt],
                                "sigma2": sig,
                            })
                    # Same snapshot but different behavior: preserve
                    # the split and return the exact discriminating
                    # suffix to the variable-convergence driver.
                    for q2 in sigma_index.get(sig, []):
                        other_rows = rows_of_state(q2)
                        if other_rows == cand_rows:
                            continue
                        pi = next((e for e, a, b in zip(
                            self._seed_E, cand_rows, other_rows)
                            if a != b), ())
                        self._snapshot_collisions.append({
                            "s1": list(access[q2]),
                            "s2": list(s + (c,)),
                            "pi": list(pi), "sigma": sig,
                        })
                elif sig in sigma_index:
                    cand_rows = rows_of(s + (c,))
                    for q2 in sigma_index[sig]:
                        if cand_rows == rows_of_state(q2):
                            tgt = q2
                            break
                if tgt is None:
                    tgt = f"q{len(access)}"
                    sigma_index.setdefault(sig, []).append(tgt)
                    state_sigma[tgt] = sig
                    state_rows[tgt] = cand_rows
                    access[tgt] = s + (c,)
                    frontier.append(tgt)
                    if guided:
                        row_index.setdefault(cand_rows, []).append(tgt)
                machine.setdefault(q, {})[c] = (label, tgt)
        return machine, access

    def _sigma_hypothesis(self) -> dict:
        """The revision's learning loop: explore under the gray-box
        conjunction (sigma + recorded-pi_q rows), refine the alphabet
        on branch fingerprints with the grown access set feeding back
        as fingerprint contexts, re-explore while the partition
        changes."""
        self._phase = "alphabet_refinement"
        changed = self.refine_abstraction()
        # A normal second hypothesis re-queries under the current SUL.  A
        # restored checkpoint instead keeps its caches for ONE continuation,
        # which is what makes resume a continuation rather than a replay.
        if self._restore_caches_once:
            self._restore_caches_once = False
        else:
            self._sigma_cache = {}
            self._row_cache = {}
        self._snapshot_collisions = []
        self._snapshot_merges = []
        while True:
            self._consume_round("snapshot_guided_exploration"
                                if self._state_identity == "snapshot_guided"
                                else "sigma_exploration")
            try:
                machine, access = self._sigma_explore()
            except _GuidedConsistencyRestart:
                changed = True
                witness = copy.deepcopy(self._last_restart_witness)
                self._last_restart_witness = None
                if witness is not None:
                    self._guided_witnesses.append(witness)
                self._evidence_version += 1
                self._sigma_cache = {}
                self._row_cache = {}
                self._snapshot_collisions = []
                self._snapshot_merges = []
                if self._checkpoint_path:
                    self.checkpoint()
                continue
            # the discovered accesses become fingerprint contexts
            # (state-sensitive alphabet refinement is unchanged by the
            # revision: admission and dedup still ride fingerprints)
            self.S = list(access.values())
            self._phase = "alphabet_refinement"
            refined = self.refine_abstraction()
            changed = changed or refined
            if not refined:
                break
            self._evidence_version += 1
            self._sigma_cache = {}
            self._row_cache = {}   # reps changed with the class set
        edges = [{"from": q, "class": c, "to": machine[q][c][1],
                  "output": machine[q][c][0]}
                 for q in sorted(machine) for c in sorted(machine[q])]
        return {"states": sorted(machine),
                "edges": edges,
                "alphabet": {c: list(self.abs.members(c))
                             for c in self.abs.classes},
                "state_count_raw": len(machine),
                "membership_queries": self._queries,
                "abstraction_refined": changed,
                "state_identity": self._state_identity,
                "seed_suffixes": len(self._seed_E),
                "snapshot_collisions": list(self._snapshot_collisions),
                "snapshot_merges": list(self._snapshot_merges),
                "guided_witnesses": copy.deepcopy(
                    self._guided_witnesses)}

    def _paper_hypothesis(self) -> dict:
        """Paper §5.3 learning: standard Mealy L* table with Eq. 1 cells.

        ``E0 = {epsilon} U Sigma``; the epsilon column is
        ``sigma(prefix)`` and every other column is the full
        ``(out, err, var)`` trajectory of the suffix.  Two accesses merge
        iff their complete rows agree (the epsilon column already forces
        the snapshot conjunct of Eq. 1).  Paper mode deliberately does not
        call ``refine_abstraction`` (fingerprint merging would collapse
        representative symbols into their base) and does not minimize
        (Eq. 1 defines the state identity).
        """
        self._seed_step_suffixes()
        while True:
            self._consume_round("paper_skeleton")
            self.make_closed()
            if self._consistent():
                break
        rows: dict[tuple, str] = {}
        access: dict[str, tuple] = {}
        for s in self.S:
            r = self._row(s)
            if r not in rows:
                q = f"q{len(rows)}"
                rows[r] = q
                access[q] = s
        machine: dict[str, dict] = {}
        pending = sorted(access)
        while pending:
            q = pending.pop(0)
            s = access[q]
            machine.setdefault(q, {})
            for c in self.abs.classes:
                succ = s + (c,)
                r = self._row(succ)
                tgt = rows.get(r)
                if tgt is None:
                    tgt = f"q{len(rows)}"
                    rows[r] = tgt
                    access[tgt] = succ
                    machine.setdefault(tgt, {})
                    pending.append(tgt)
                machine[q][c] = (self._paper_cell(s, (c,)), tgt)
        edges = [{"from": q, "class": c, "to": machine[q][c][1],
                  "output": machine[q][c][0]}
                 for q in sorted(machine) for c in sorted(machine[q])]
        return {"states": sorted(machine), "edges": edges,
                "alphabet": {c: list(self.abs.members(c))
                             for c in self.abs.classes},
                "accesses": {q: list(access[q]) for q in access},
                "state_count_raw": len(machine),
                "membership_queries": self._queries,
                "abstraction_refined": False,
                "state_identity": "paper",
                "e_zero": len(self.E), "cells": len(self.T)}

    def _empty_result(self) -> dict:
        result = {
            "states": [], "edges": [],
            "alphabet": {c: list(self.abs.members(c))
                         for c in self.abs.classes},
            "state_count_raw": 0,
            "membership_queries": self._queries,
            "abstraction_refined": False,
        }
        if self._state_identity in ("sigma", "snapshot_guided", "paper"):
            result.update({
                "state_identity": self._state_identity,
                "seed_suffixes": len(self._seed_E),
                "snapshot_collisions": list(self._snapshot_collisions),
                "snapshot_merges": list(self._snapshot_merges),
            })
        return result

    def _finish_result(self, result: dict) -> dict:
        result.update({
            "complete": True,
            "status": "complete",
            "guided_rounds": self._round,
            "runs": self._used_runs(),
            "run_budget": self._max_runs,
            "round_budget": self._max_rounds,
            "resume_count": self._resume_count,
        })
        self._last_hypothesis = copy.deepcopy(result)
        self._last_incomplete = None
        return result

    def _incomplete(self, reason: str, *, phase: str = None,
                    witness=None) -> dict:
        """Structured exhaustion: normal result keys + evidence + checkpoint.

        If an earlier complete hypothesis exists it is returned as a STALE
        machine, explicitly marked incomplete.  Before the first hypothesis
        the machine fields are empty; consumers must inspect ``complete``
        rather than treating empty edges as a learned one-state machine.
        """
        result = (copy.deepcopy(self._last_hypothesis)
                  if self._last_hypothesis is not None
                  else self._empty_result())
        info = {
            "reason": reason,
            "phase": phase or self._phase,
            "round": self._round,
            "round_budget": self._max_rounds,
            "runs": self._used_runs(),
            "run_budget": self._max_runs,
            "witness": copy.deepcopy(witness),
        }
        result.update({
            "complete": False,
            "status": "incomplete",
            "incomplete": info,
            "membership_queries": self._queries,
            "guided_rounds": self._round,
            "runs": self._used_runs(),
            "run_budget": self._max_runs,
            "round_budget": self._max_rounds,
            "resume_count": self._resume_count,
        })
        # Save after attaching the disclosure so the checkpoint records the
        # terminal reason as well as all resumable table evidence.
        self._phase = info["phase"]
        state = self.checkpoint()
        state["incomplete"] = copy.deepcopy(info)
        destination = self._checkpoint_path
        if destination:
            tmp = destination + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=1, sort_keys=True)
            os.replace(tmp, destination)
        result["checkpoint"] = state
        result["checkpoint_path"] = destination
        self.last_checkpoint = state
        self._last_incomplete = result
        self.close_pool()
        return result

    def hypothesis(self) -> dict:
        """Build a hypothesis, or return a structured incomplete result.

        The five v2 behavior changes are opt-in by budget use except for the
        finite default round limit (64, replacing v1's eight-plus-unguarded-
        ninth design) and snapshot Pi bridging in apply_counterexample.
        """
        try:
            return self._finish_result(self._hypothesis_once())
        except _LearnerBudgetExceeded as exc:
            return self._incomplete(
                "run_budget_exhausted", phase=exc.phase,
                witness={"runs": exc.runs, "limit": exc.limit})
        except _LearnerRoundExceeded as exc:
            return self._incomplete(
                "round_budget_exhausted", phase=exc.phase,
                witness={"rounds": exc.rounds, "limit": exc.limit,
                         "guided_witnesses": copy.deepcopy(
                             self._guided_witnesses)})
        except _GuidedNoProgress as exc:
            return self._incomplete(
                "guided_no_progress", witness=exc.witness)
        except _GuidedConsistencyRestart:
            # Defensive conversion: no guided restart is allowed to escape
            # the public API, including a future code path outside the loop.
            return self._incomplete(
                "unhandled_guided_restart",
                witness=self._last_restart_witness)

    def _hypothesis_once(self) -> dict:
        """Refine the alphabet on branch fingerprints, relearn to a
        closed+consistent table, minimize, and emit the machine:
        states (minimized ids), edges (from, class, to, output), the
        alphabet as class -> concrete members, the raw pre-minimization
        state count, and the membership-query count."""
        if self._state_identity == "paper":
            return self._paper_hypothesis()
        if self._state_identity in ("sigma", "snapshot_guided"):
            return self._sigma_hypothesis()
        self._consume_round("row_skeleton")
        self._phase = "row_alphabet_refinement"
        changed = self.refine_abstraction()
        self._prune_stale()   # merges delete class ids _consistent put in E
        self._seed_step_suffixes()
        self._phase = "row_skeleton"
        self.make_closed()
        while not self._consistent():
            self.make_closed()
        # access-context FEEDBACK, both policies (was "access"-only):
        # the first refinement pass runs on a fresh table (S = {ε}), so
        # its contexts are the fresh state plus, under "single",
        # single-step prefixes - NEITHER contains the multi-symbol
        # accesses closure discovers afterwards. A merge that survives
        # every depth-1 context but diverges at a depth-2+ access (the
        # OpenSSL 1.2 cell: ccs rode a class whose representative
        # answered err1 where ccs itself is ACCEPTED after cke) was
        # then permanent - the machine carried the representative's
        # output for the member. Feed the grown access sequences back
        # into refinement, relearning after every partition change,
        # until the partition stabilizes - the context set still grows
        # with the STATE count, never the alphabet. What this can never
        # catch: splits whose distinguishing state is reachable only
        # through a NON-representative member (access sequences execute
        # representatives) - that residual is disclosed, and
        # apply_counterexample is the recovery path. A partition that
        # was already honest costs one extra refine (returns False
        # immediately, no relearn).
        while True:
            self._consume_round("row_access_feedback")
            self._phase = "row_alphabet_refinement"
            if not self.refine_abstraction():
                break
            self._evidence_version += 1
            self.S = [()]
            # the teacher-pinned suffixes survive the relearn - they
            # are concrete symbols (stale-proof) and the only table
            # evidence of member-reachable states
            self.E = [()] + list(self._e_pinned)
            self._seed_step_suffixes()
            self.T = {}
            self._phase = "row_skeleton"
            self.make_closed()
            while not self._consistent():
                self.make_closed()
        row_state: Dict[Tuple[str, ...], str] = {}
        access: Dict[str, Tuple[str, ...]] = {}
        for s in self.S:
            r = self._row(s)
            if r not in row_state:
                q = f"q{len(row_state)}"
                row_state[r] = q
                access[q] = s
        machine: Dict[str, Dict[str, Tuple[str, str]]] = {}
        for q, s in access.items():
            machine[q] = {c: (self._output(s, (c,)),
                              row_state[self._row(s + (c,))])
                          for c in self.abs.classes}
        state_block = self._minimize(machine)
        rep_of_block: Dict[str, str] = {}
        for q in sorted(machine):
            rep_of_block.setdefault(state_block[q], q)
        edges = [{"from": b,
                  "class": c,
                  "to": state_block[machine[rep_of_block[b]][c][1]],
                  "output": machine[rep_of_block[b]][c][0]}
                 for b in sorted(rep_of_block)
                 for c in sorted(machine[rep_of_block[b]])]
        return {"states": sorted(rep_of_block),
                "edges": edges,
                # COPIES, not the live member lists: the pass and any
                # later refinement mutate class_members in place, and a
                # consumer holding this dict across teacher_pass()/
                # apply_counterexample() would watch its "snapshot"
                # shrink as classes split under it (found live by the
                # fixed-point pass script: survivor sizes summed to 257
                # of 357 symbols).
                "alphabet": {c: list(self.abs.members(c))
                             for c in self.abs.classes},
                "state_count_raw": len(machine),
                "membership_queries": self._queries,
                "abstraction_refined": changed}
        # release the worker pool (and its C harness children) at the
        # end of every hypothesis round: without this the pool stays
        # resident through the surrounding multi-stage run (pool audit
        # finding 12) and the atexit hook pins the learner against GC.
        # _pool() rebuilds on demand if a later round prefetches again.
        self.close_pool()

    # -- alphabet abstraction refinement -----------------------------------

    def _member_fingerprints(self, member: str
                             ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """The CONTEXT-SENSITIVE branch fingerprint of one symbol: the
        (key, full) signatures from EVERY discovered access state (self.S),
        concatenated in a stable order. Two symbols merge only when they
        agree in every context - a state-dependent branch difference (same
        fresh-state trace, different trace from some state) is a split.
        Cached per (member, context)."""
        parts_key: List[str] = []
        parts_full: List[str] = []
        for ctx in self._contexts():
            fp = self._fingerprint_in(member, ctx)
            parts_key.extend(fp[0])
            parts_full.extend(fp[1])
        return (tuple(parts_key), tuple(parts_full))

    def _contexts(self) -> List[Tuple[str, ...]]:
        """Where fingerprints are taken FROM: every access sequence in the
        table, PLUS (context_policy "single", the default) a single-step
        context for EVERY concrete symbol. The single-step set is what
        makes context sensitivity survive representative execution: a
        merged member that never serves as a representative would
        otherwise be invisible as a STATE DRIVER (the 'open' inside a
        close-class can still open, and only from that state do some
        branch differences appear).

        context_policy "access" keeps ONLY the access sequences: a
        context set that grows with the state count, not the alphabet.
        On a state-bearing SUL under mutation-driven alphabet growth the
        single-step set grows every round, and each new context can
        split existing classes - the partition fragments faster than
        promotion can probe it and a fixed point is unreachable. Under
        "access" the member-driving residual is DISCLOSED, not caught:
        the teacher (apply_counterexample) is the recovery path.

        With ``context_depth >= 2`` every ordered PAIR of concrete
        symbols is added too. The table only ever executes
        representatives, so a state whose depth-1 step is a
        NON-representative member and whose second step is any symbol is
        otherwise never a fingerprint origin - the deep
        representative-execution residual (unit-proven by DeepContextSul:
        two symbols agreeing at every depth <= 1 state and diverging only
        from depth-2 states merge wrongly at depth 1)."""
        ctxs = set(self.S) or {()}
        if self._context_policy == "access":
            return sorted(ctxs)
        for m in self.abs.symbol_class:
            ctxs.add((m,))
        if self._context_depth >= 2:
            syms = sorted(self.abs.symbol_class)
            for a in syms:
                for b in syms:
                    ctxs.add((a, b))
        return sorted(ctxs)

    def _fingerprint_in(self, member: str, ctx: Tuple[str, ...]
                        ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        ck = (member, ctx)
        if ck not in self._fp_cache:
            # SulAdapter fingerprints execute prefix+[member].  Duck-typed
            # adapters with a numeric runs counter use their measured delta
            # through _used_runs; adapters without one (including SulAdapter)
            # must charge this same documented upper bound to _cost_runs.
            # Charging only the precheck would bound neither actual work nor
            # subsequent admission decisions.
            self._check_run_budget(len(ctx) + 1)
            try:
                fp = self.sul.symbol_fingerprint(
                    member, [self._rep(c) for c in ctx])
            except Exception as exc:  # a crashing symbol is its own branch
                if (getattr(self.sul, "fingerprint_errors_fatal", False)
                        and not isinstance(getattr(self.sul, "runs", None),
                                           (int, float))):
                    # A fatal re-raise must not bypass the fallback charge:
                    # an abort/retry or checkpoint/retry path still executed
                    # the fingerprint attempt, so charge it BEFORE raising
                    # (nonfatal paths fall through to the standard charge
                    # below - no double counting).
                    self._cost_runs += len(ctx) + 1
                if getattr(self.sul, "fingerprint_errors_fatal", False):
                    raise
                fp = ((f"crash:{type(exc).__name__}",),
                      (f"crash:{type(exc).__name__}:{exc}",))
            if not isinstance(getattr(self.sul, "runs", None), (int, float)):
                # The built-in adapter has no runs attribute.  Charge the
                # prechecked prefix+1 upper bound even when a dispatch raised:
                # conservative accounting is preferable to hiding partial
                # prefix work.  Numeric adapters are already measured, so this
                # branch deliberately avoids double counting them.
                self._cost_runs += len(ctx) + 1
            # equality-preserving COMPACT storage: fingerprints are only
            # ever compared for equality, but a rich SUL's traced runs
            # carry 1e4-1e5 line ids each, and |symbols| x |contexts|
            # cached entries of raw sequences OOM-killed the paramiko
            # field A/B at 32 GB anon RSS (with CPython's gen-2 GC
            # walking the retained tuples into a crawl first - the
            # single-context run that looked merely SLOW was the same
            # leak pre-OOM). Digest the full level at the cache
            # boundary: partitions stay byte-identical (equality modulo
            # a 2^-128 collision) at ~100 B an entry. The key level
            # stays exact - it is small, and its lines are read by the
            # barrier telemetry.
            h = hashlib.blake2b(digest_size=16)
            for item in fp[1]:
                # repr, not .encode: unit-test SULs hand-write fingerprints
                # whose full level nests tuples/ints; CPython's repr of
                # str/int/tuple is deterministic (no hash randomization)
                h.update(repr(item).encode("utf-8", "surrogateescape"))
                h.update(b"\x00")
            self._fp_cache[ck] = (fp[0], (f"@full:{h.hexdigest()}",))
        return self._fp_cache[ck]

    def refingerprint(self) -> None:
        """Drop cached fingerprints - call when the instrumentation
        evidence changes (e.g. a context-sensitive re-run or a new
        tracer scope), so the next refinement observes it."""
        self._fp_cache.clear()

    def refine_abstraction(self) -> bool:
        """Local merge/split on two-level branch fingerprints:
        - SPLIT every class whose members' (key, full) signatures
          disagree (each minority group promoted, member by member);
        - MERGE classes whose representatives agree on BOTH levels - the
          key level is the MERGE BARRIER (LLM-identified auth /
          access-control lines): agreement there is required even if a
          future compacted ``full`` (bitmap / hash) were to coincide;
        - teacher-separated pairs (``apply_counterexample``) are sticky:
          classes containing them are split, and no merge may reunite
          them - context-free fingerprints cannot override a behavioral
          difference the teacher actually observed.
        Converges: after one split and one merge pass every class is
        internally signature-consistent and no two classes share a
        representative signature - a fixed point.
        Returns True when the abstraction changed (the table relearns)."""
        changed = False
        while True:
            split = False
            for c in list(self.abs.classes):
                groups: Dict[tuple, List[str]] = {}
                for m in sorted(self.abs.members(c)):
                    groups.setdefault(self._member_fingerprints(m),
                                      []).append(m)
                for ms in list(groups.values())[1:]:
                    for m in ms:
                        self.abs.split(c, m)
                        split = True
            if split:
                changed = True
                continue
            # teacher separations inside one class: promote one member
            # of each separated pair (fp-blind - the difference lives in
            # context, not in the single-shot trace)
            for c in list(self.abs.classes):
                members = list(self.abs.members(c))
                for i, m in enumerate(members):
                    for n in members[i + 1:]:
                        if frozenset((m, n)) in self._separated:
                            self.abs.split(c, n)
                            split = True
                            members = list(self.abs.members(c))
            if split:
                changed = True
                continue
            reps: Dict[tuple, str] = {}
            merged = False
            for c in list(self.abs.classes):
                sig = self._member_fingerprints(self._rep(c))
                other = reps.get(sig)
                if other is not None:
                    conflict = any(frozenset((m, n)) in self._separated
                                   for m in self.abs.members(other)
                                   for n in self.abs.members(c))
                    if not conflict:
                        reps[sig] = self.abs.merge(self._rep(other),
                                                   self._rep(c))
                        merged = True
                else:
                    reps[sig] = c
            if merged:
                changed = True
                continue
            return changed

    # -- teacher entry point -------------------------------------------------

    def _partition_signature(self) -> str:
        """Exact class/member order state relevant to CE encoding/progress."""
        return repr([(c, list(self.abs.members(c)))
                     for c in self.abs.classes])

    def _apply_counterexample(self, seq: List[str], *, output=None,
                              identity=None) -> bool:
        word = tuple(seq)
        identity = tuple(identity if identity is not None else word)
        signature = repr(output)
        history_key = (identity, signature)
        partition = self._partition_signature()
        encoding_key = (identity, signature, word, partition)
        previous = self._ce_history.get(history_key, 0)
        encoding_previous = self._ce_encoding_history.get(encoding_key, 0)
        if encoding_previous \
                and encoding_previous + 1 >= self._repeat_ce_limit:
            self.last_counterexample = {
                "complete": False, "status": "incomplete",
                "reason": "repeated_counterexample",
                "sequence": list(identity), "encoded": list(word),
                "output": signature, "presentations": previous + 1,
                "encoding_presentations": encoding_previous + 1,
                "progress": False, "split": False,
            }
            return False

        seen: Dict[str, str] = {}
        split = False
        separated = None
        for sym in word:
            c = self.abs.class_of(sym)
            first = seen.get(c)
            if first is not None and first != sym:
                self._separated.add(frozenset((first, sym)))
                self.abs.split(c, sym)
                separated = [first, sym]
                split = True
                break
            seen.setdefault(c, sym)

        pinned = self._pin_counterexample_suffixes(word, include_full=True)
        progress = split or bool(pinned["added_E"] or pinned["added_Pi"])
        if progress:
            self._evidence_version += 1
            self.T.clear()      # representatives and columns may have changed
            self._fp_cache.clear()
            self._sigma_cache = {}
            self._row_cache = {}
        self._ce_history[history_key] = previous + 1
        self._ce_encoding_history[encoding_key] = encoding_previous + 1
        if progress:
            reason = "incorporated"
        elif previous and previous + 1 >= self._repeat_ce_limit:
            # A newly computed encoding was examined and still could make no
            # progress.  Preserve the established repeated-CE disclosure;
            # crucially, this decision happens AFTER the encoding/split pass.
            reason = "repeated_counterexample"
        else:
            reason = "counterexample_no_progress"
        self.last_counterexample = {
            "complete": progress, "status": "complete" if progress
            else "incomplete",
            "reason": reason, "sequence": list(identity),
            "encoded": list(word), "output": signature,
            "presentations": previous + 1,
            "encoding_presentations": encoding_previous + 1,
            "progress": progress,
            "split": split, "separated": separated,
            "added_E": [list(e) for e in pinned["added_E"]],
            "added_Pi": [list(e) for e in pinned["added_Pi"]],
            "semantic_aliases": [list(e)
                                 for e in pinned["semantic_aliases"]],
        }
        # Backward-compatible bool: True means a CLASS SPLIT, as in v1.
        # Suffix-only progress is disclosed through last_counterexample.
        return split

    def apply_counterexample(self, seq: List[str], output=None) -> bool:
        """Consume member-level evidence and pin every non-alias CE suffix.

        v1 pinned only proper suffixes in E and only after a class split.
        v2 also accepts representative-only CEs, adds the full CE when it is
        new evidence, bridges concrete suffixes into snapshot Pi, invalidates
        all affected caches, and detects semantic aliases/exact repeats.
        The return contract is unchanged: True iff a class was split.  Use
        ``last_counterexample`` or ``recover_counterexample`` for structured
        suffix-only progress/no-progress information.
        """
        return self._apply_counterexample(seq, output=output)

    @staticmethod
    def _conformance_key(value):
        """The drivers' behavioral comparison: (out, err), never VAR."""
        step = value
        if isinstance(value, str):
            try:
                step = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return (value, None)
        if isinstance(step, dict):
            return (step.get("out"), step.get("err"))
        try:
            return (dict(step).get("out"), dict(step).get("err"))
        except (TypeError, ValueError):
            return (step, None)

    def _verify_counterexample(self, hypothesis, word):
        if not hypothesis.get("edges"):
            return {"resolved": False, "reason": "empty_hypothesis"}
        delta = {(e["from"], e["class"]): (e["to"], e["output"])
                 for e in hypothesis["edges"]}
        if self._state_identity in ("sigma", "snapshot_guided", "paper"):
            root = "q0"
        else:
            targets = {e["to"] for e in hypothesis["edges"]}
            roots = [e["from"] for e in hypothesis["edges"]
                     if e["from"] not in targets]
            root = roots[0] if roots else "m0"
        if root not in {e["from"] for e in hypothesis["edges"]}:
            return {"resolved": False, "reason": "missing_initial_state"}
        self._phase = "counterexample_verification"
        observed = self._run_sequence(word)
        if not isinstance(observed, (list, tuple)):
            return {
                "resolved": False, "reason": "invalid_observation",
                "expected_steps": len(word),
                "observed_type": type(observed).__name__,
            }
        if len(observed) != len(word):
            # zip(word, observed) silently ignores a missing suffix.  A replay
            # is resolved only after EVERY literal CE step was observed and
            # compared; empty, short, and overlong observations are witnesses
            # of an incomplete SUL replay instead.
            return {
                "resolved": False, "reason": "incomplete_observation",
                "steps": len(observed), "expected_steps": len(word),
                "observed_steps": len(observed),
            }
        state = root
        for i, (symbol, step) in enumerate(zip(word, observed)):
            if step is None:
                return {
                    "resolved": False, "reason": "invalid_observation",
                    "step": i, "symbol": symbol,
                    "expected_steps": len(word), "observed_steps": len(observed),
                }
            c = self.abs.class_of(symbol)
            if (state, c) not in delta:
                return {"resolved": False, "step": i,
                        "reason": "missing_transition", "symbol": symbol}
            state, label = delta[(state, c)]
            if self._conformance_key(label) != self._conformance_key(step):
                return {
                    "resolved": False, "step": i, "symbol": symbol,
                    "expected": self._conformance_key(label),
                    "observed": self._conformance_key(step),
                }
        return {"resolved": True, "steps": len(word)}

    def recover_counterexample(self, seq: List[str], *, access=(),
                               expected=None, observed=None) -> dict:
        """Encode, incorporate, relearn, and replay ONE conformance CE.

        ``seq`` is the literal CE suffix and ``access`` its state access;
        callers holding the full word simply omit ``access``.  The first
        non-representative member is encoded as access+[representative,
        member]+tail before apply_counterexample.  Representative-only CEs
        go through the full-CE/member-column path.  A repeated/no-op CE is a
        structured incomplete result, never another silent pinning round.
        """
        word = list(access) + list(seq)
        encoded = list(word)
        for i, symbol in enumerate(word):
            c = self.abs.class_of(symbol)
            representative = self._rep(c)
            if representative != symbol:
                encoded = word[:i] + [representative, symbol] + word[i + 1:]
                break
        output = (expected, observed)
        split = self._apply_counterexample(
            encoded, output=output, identity=word)
        disclosure = self.last_counterexample
        if not disclosure["progress"]:
            return self._incomplete(
                disclosure["reason"], phase="counterexample_recovery",
                witness=disclosure)
        try:
            hypothesis = self.hypothesis()
        except _LearnerBudgetExceeded as exc:
            return self._incomplete(
                "run_budget_exhausted", phase=exc.phase,
                witness={"runs": exc.runs, "limit": exc.limit})
        if not hypothesis.get("complete", False):
            hypothesis["counterexample"] = disclosure
            return hypothesis
        try:
            verification = self._verify_counterexample(hypothesis, word)
        except _LearnerBudgetExceeded as exc:
            return self._incomplete(
                "run_budget_exhausted", phase=exc.phase,
                witness={"runs": exc.runs, "limit": exc.limit})
        hypothesis["counterexample"] = {
            "recovery": disclosure,
            "literal_sequence": word,
            "encoded_sequence": encoded,
            "class_split": split,
            "verification": verification,
        }
        if not verification["resolved"]:
            return self._incomplete(
                "counterexample_unresolved",
                phase="counterexample_verification",
                witness=hypothesis["counterexample"])
        return hypothesis

    def apply_conformance_feedback(self, feedback: dict) -> dict:
        """Adapter for paper_gated_relearn's serializable feedback entry."""
        return self.recover_counterexample(
            feedback["sequence"],
            expected=feedback.get("expected"),
            observed=feedback.get("observed"))

    def teacher_pass(self, max_runs: int = None) -> List[List[str]]:
        """Run the behavioral pass under both its query and global budgets."""
        self._phase = "teacher_pass"
        try:
            return self._teacher_pass_impl(max_runs)
        except _LearnerBudgetExceeded as exc:
            if not hasattr(self, "last_pass"):
                self.last_pass = {"runs": 0, "beyond": []}
            self.last_pass["budget_hit"] = True
            self.last_pass["incomplete"] = "run_budget_exhausted"
            self._incomplete("run_budget_exhausted", phase=exc.phase,
                             witness={"runs": exc.runs,
                                      "limit": exc.limit})
            return []

    def _teacher_pass_impl(self, max_runs: int = None) -> List[List[str]]:
        """The behavioral equivalence check over every merged class:
        each non-representative member is executed CONCRETELY (the
        table only ever runs representatives) against its class's
        representative, over every access prefix x every suffix in E
        plus one rep step of every class. A diverging output is a
        counterexample; it is applied immediately (sticky split + the
        CE tail joins E) and the scan repeats - each CE splits one
        class, so the loop terminates. Returns the applied CE
        sequences; empty means every merge SURVIVES behavioral
        equivalence (the fingerprints' partition is behaviorally
        real, not just trace-real).

        This is the teacher's equivalence query, concretized for the
        abstraction setting: the hypothesis is the PARTITION, and a
        wrong merge is a member that behaves unlike its representative
        somewhere the table never looked - the member-reachable
        residual the context policies disclose.

        COST-AWARE mode (``max_runs`` - for SULs whose runs are not
        msgsock-cheap; the msgsock fixed-point pass cost 15.6M runs):
        the scan counts SUL runs and stops when the budget is spent -
        counterexamples found so far stay applied - visiting classes
        SIZE-DESCENDING (a wrong merge in a 200-member class matters
        more than one in a 2-member class). ``self.last_pass`` is the
        disclosure either way: ``runs`` executed (including the
        prelude below), ``budget_hit``, and ``beyond`` - the
        BEYOND-BUDGET members. Those are the one skip this pass
        always makes, budgeted or not: a member whose fresh
        single-shot outcome is ``budget_exceeded`` is not behaviorally
        observable (its dispatch is killed at the observation
        budget), so comparing the canonical budget sentinel against
        itself carries no behavioral information - pairs where BOTH
        sides are beyond are skipped and DISCLOSED, not checked (the
        budget class would otherwise cost five wall-clock seconds per
        sequence). The fresh-outcome prelude costs one run per symbol
        and always completes."""
        ces: List[List[str]] = []
        cache: Dict[Tuple[str, ...], str] = {}
        stats = {"runs": 0, "budget_hit": False, "beyond": []}
        self.last_pass = stats

        class _Stop(Exception):
            pass

        def out(seq: Tuple[str, ...]) -> str:
            if seq not in cache:
                if max_runs is not None and stats["runs"] >= max_runs:
                    stats["budget_hit"] = True
                    raise _Stop()
                obs = self._run_sequence(seq)
                stats["runs"] += 1
                self._queries += 1
                last = obs[-1] if obs else None
                # EMITTER granularity, the homogeneity convention: a
                # member whose outcome differs only in DATA fields
                # (buffered byte counts, delivered lengths) is the
                # method's data-not-branch merge, CORRECT to keep -
                # the whole-outcome comparison would undo every one
                # of them (84 false counterexamples on the msgsock
                # round-1 partition before this)
                if isinstance(last, dict):
                    cache[seq] = repr(last.get("out"))
                else:
                    cache[seq] = repr(last)
            return cache[seq]

        # fresh single-shot outcome of every symbol, once: identifies
        # the beyond-budget members (the disclosed skip below)
        fresh: Dict[str, str] = {}
        for sym in sorted(self.abs.symbol_class):
            obs = self._run_sequence([sym])
            stats["runs"] += 1
            last = obs[-1] if obs else None
            fresh[sym] = (repr(last.get("out")) if isinstance(last, dict)
                          else repr(last))
            if fresh[sym] == repr("budget_exceeded"):
                stats["beyond"].append(sym)
        beyond = repr("budget_exceeded")

        try:
            while True:
                suffixes = list(self.E) + [(c,) for c in self.abs.classes]
                order = self.abs.classes
                if max_runs is not None:
                    # biggest classes first: where a wrong merge
                    # matters most, before the budget can run out
                    order = sorted(
                        order, key=lambda c: -len(self.abs.members(c)))
                found = None
                for s in list(self.S):
                    access = tuple(self._rep(c) for c in s)
                    for c in list(order):
                        members = self.abs.members(c)
                        rep = members[0]
                        for m in members[1:]:
                            if fresh[m] == beyond and fresh[rep] == beyond:
                                continue    # beyond-budget: disclosed
                            for e in suffixes:
                                esym = tuple(self._rep(x) for x in e)
                                a = access + (rep,) + esym
                                b = access + (m,) + esym
                                if out(a) != out(b):
                                    # the CE sequence: access + rep + m +
                                    # the distinguishing suffix (its tail
                                    # joins E via apply_counterexample)
                                    found = list(access) + [rep, m] \
                                        + list(esym)
                                    break
                            if found:
                                break
                        if found:
                            break
                    if found:
                        break
                if found is None:
                    return ces
                self.apply_counterexample(found)
                ces.append(found)
        except _Stop:
            return ces
        except _LearnerBudgetExceeded as exc:
            stats["budget_hit"] = True
            stats["incomplete"] = "run_budget_exhausted"
            self._incomplete("run_budget_exhausted", phase=exc.phase,
                             witness={"runs": exc.runs,
                                      "limit": exc.limit})
            return ces
