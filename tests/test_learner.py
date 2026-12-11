"""Unit tests for the L* learner with instrumentation-guided alphabet
abstraction (src/refinefsm/learner.py).

Pure Python, no target dependencies: the SUL is a stub whose outcome
dicts and (key, full) fingerprints are dictated by the test, plus one
real sys.settrace pass through a toy branch function."""

import os
import signal
import sys
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from refinefsm.learner import (AlphabetAbstraction, MealyLearner,  # noqa: E402
                               SulAdapter, line_capture)


class StubSul:
    """Duck-typed SUL: canned outcomes and canned fingerprints."""

    def __init__(self, outcomes, fingerprints, crash=()):
        self.outcomes = outcomes
        self.fps = dict(fingerprints)
        self.crash = set(crash)
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += 1
        return [dict(self.outcomes[s]) for s in seq]

    def symbol_fingerprint(self, symbol, prefix=()):
        if symbol in self.crash:
            raise RuntimeError("boom")
        return self.fps[symbol]


class ContextSul:
    """State-dependent BRANCHES with IDENTICAL outputs: open/close flip a
    flag; from the opened state a and b take DIFFERENT branches, from the
    fresh state the SAME branch. Outputs are equal everywhere, so only the
    context-sensitive fingerprint can tell a and b apart."""

    def __init__(self):
        self.opened = False

    def run_sequence(self, seq):
        obs = []
        for s in seq:
            if s == "open":
                self.opened = True
                o = "opened"
            elif s == "close":
                self.opened = False
                o = "closed"
            else:            # a and b: same output, branch depends on state
                o = "r"
            obs.append({"out": o})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        opened = False
        for s in prefix:
            if s == "open":
                opened = True
            elif s == "close":
                opened = False
        if symbol in ("a", "b"):
            branch = ("X" if symbol == "a" else "Y") if opened else "Z"
            return (branch,), (branch,)
        return ("k",), ("k",)


class DeepContextSul:
    """Depth-2 branch divergence: a and b take the SAME branch from every
    0- and 1-step state, DIFFERENT branches once two steps have run.
    Outputs are identical everywhere; the single-step contexts cannot
    see the difference (the deep representative-execution residual),
    the pair contexts can."""

    def run_sequence(self, seq):
        return [{"out": "r"} for _ in seq]

    def symbol_fingerprint(self, symbol, prefix=()):
        if symbol in ("a", "b"):
            if len(prefix) >= 2:
                branch = "X" if symbol == "a" else "Y"
            else:
                branch = "Z"
            return (branch,), (branch,)
        return ("k",), ("k",)


class RepReachableSul:
    """Access-feedback twin of ContextSul: the state that splits a/b is
    reachable through 'go', and 'go' carries a fresh-state fingerprint of
    its own (unlike ContextSul, where the flag-setter 'open' shares its
    class with the rep 'close'), so 'go' IS its class's representative.
    The access-sequence context ('go',) - once hypothesis() feeds the
    grown access sequences back into refinement - catches the split by
    fingerprints alone, no teacher."""

    def run_sequence(self, seq):
        obs, opened = [], False
        for s in seq:
            if s == "go":
                opened = True
                obs.append({"out": "g"})
            elif s == "end":
                opened = False
                obs.append({"out": "o"})
            else:
                obs.append({"out": "r"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        opened = False
        for s in prefix:
            if s == "go":
                opened = True
            elif s == "end":
                opened = False
        if symbol in ("a", "b"):
            branch = ("X" if symbol == "a" else "Y") if opened else "Z"
            return (branch,), (branch,)
        return ((symbol,),), ((symbol,),)


class PollutionSul:
    """The pollution probe's unit twin (open problem 6): a and b both
    move to a POLUTED state, but WHICH pollution depends on the member;
    the branch fingerprints are BLIND to the difference, so a and b
    merge, and the table - whose class-level suffixes execute
    REPRESENTATIVES only - can never reach the b-polluted state as a
    row. Only the teacher observes the divergence (c drains: p1 vs p2),
    and only a CONCRETE-symbol suffix column (the CE tail) lets the
    machine follow: without it the split changes the partition but the
    emitted machine never shows p2 (the probe: classes 6->8, machine
    stuck)."""

    def __init__(self):
        self.pollution = None

    def run_sequence(self, seq):
        self.pollution = None          # one harness per sequence
        obs = []
        for s in seq:
            if s in ("a", "b"):
                self.pollution = s
                obs.append({"out": "x"})
            else:                      # c drains, then fresh
                obs.append({"out": {"a": "p1", "b": "p2"}.get(
                    self.pollution, "f0")})
                self.pollution = None
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        if symbol in ("a", "b"):
            return ("k",), ("k",)     # fp-blind: the merge is honest
        return ("m",), ("m",)


class StatefulSul:
    """Two-branch SUL: open/close/ping with a persistent open flag.
    run_sequence RESETS the flag: the learner's contract is one fresh
    harness per sequence (the base class's harness_factory), and the
    stub IS the harness. Before the step-suffix seeding, the sparse E
    hid this fixture's missing reset - the history dependence surfaced
    as a phantom third state."""

    def __init__(self):
        self.opened = False
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += 1
        self.opened = False
        obs = []
        for s in seq:
            if s == "open":
                o = "opened" if not self.opened else "already"
                self.opened = True
            elif s == "close":
                o = "closed" if self.opened else "noop"
                self.opened = False
            else:
                o = "pong"
            obs.append({"out": o})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        saved = self.opened
        try:
            obs = self.run_sequence([symbol])
        finally:
            self.opened = saved
        out = obs[-1]["out"]
        return (f"out:{out}",), (f"out:{out}",)


def _toy_branch(mode):
    x = 0
    if mode == "A":
        y = 2
    else:
        x = 3
    return x


def _toy_loop(mode):
    total = 0
    for i in range(3 if mode == "A" else 2):
        total += i
    return total


class TestAlphabetAbstraction(unittest.TestCase):

    def test_same_branch_different_data_merges(self):
        sul = StubSul(
            outcomes={"a": {"out": "emit", "wire": "aaaa"},
                      "b": {"out": "emit", "wire": "bbbb"}},
            fingerprints={"a": (("k",), ("f",)), "b": (("k",), ("f",))})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b"]))
        h = learner.hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a", "b"]})
        self.assertEqual(len(h["states"]), 1)
        self.assertGreater(h["membership_queries"], 0)

    def test_different_branches_stay_split(self):
        sul = StubSul(
            outcomes={"a": {"out": "oa"}, "b": {"out": "ob"}},
            fingerprints={"a": (("k1",), ("f1",)),
                          "b": (("k2",), ("f2",))})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b"]))
        h = learner.hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a"], "b": ["b"]})

    def test_key_barrier_blocks_merge(self):
        """Same full trace, different key-position behavior: the LLM-
        picked key lines are a merge barrier - the pair must NOT merge."""
        sul = StubSul(
            outcomes={"a": {"out": "oa"}, "b": {"out": "ob"}},
            fingerprints={"a": (("k1",), ("f",)), "b": (("k2",), ("f",))})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b"]))
        h = learner.hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a"], "b": ["b"]})

    def test_late_divergence_splits(self):
        sul = StubSul(
            outcomes={"a": {"out": "oa"}, "b": {"out": "ob"}},
            fingerprints={"a": (("k",), ("f",)), "b": (("k",), ("f",))})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b"]))
        h1 = learner.hypothesis()
        self.assertEqual(h1["alphabet"], {"a": ["a", "b"]})
        # later evidence: the merged pair disagrees on the full trace
        sul.fps["b"] = (("k",), ("g",))
        learner.refingerprint()
        h2 = learner.hypothesis()
        self.assertIs(h2["abstraction_refined"], True)
        self.assertEqual(h2["alphabet"], {"a": ["a"], "a/b": ["b"]})

    def test_crashing_symbol_is_its_own_class(self):
        sul = StubSul(
            outcomes={"a": {"out": "oa"}, "b": {"out": "ob"},
                      "c": {"out": "oc"}},
            fingerprints={"a": (("k",), ("f",)), "c": (("k",), ("f",))},
            crash={"b"})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b", "c"]))
        h = learner.hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a", "c"], "b": ["b"]})

    def test_teacher_counterexample_splits(self):
        sul = StubSul(
            outcomes={"a": {"out": "oa"}, "b": {"out": "ob"}},
            fingerprints={"a": (("k",), ("f",)), "b": (("k",), ("f",))})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b"]))
        learner.hypothesis()  # merges a and b
        self.assertIs(learner.apply_counterexample(["a", "b"]), True)
        self.assertIs(learner.apply_counterexample(["a"]), False)
        h = learner.hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a"], "a/b": ["b"]})

    def test_context_sensitive_fingerprints_split(self):
        """Same fresh-state branch, different branch from the opened
        state, IDENTICAL outputs everywhere: only the context-sensitive
        fingerprint can split the pair (open problem #1's first half).
        The split needs the single-step contexts: the opened state is
        reachable only through 'open', which merges into the close class
        and would never run as a representative."""
        sul = ContextSul()
        learner = MealyLearner(sul, AlphabetAbstraction(
            ["open", "close", "a", "b"]))
        h = learner.hypothesis()
        # the (open,) context makes the fingerprints differ in round one:
        # the pair never merges at all
        self.assertEqual(h["alphabet"]["a"], ["a"])
        self.assertEqual(h["alphabet"]["b"], ["b"])
        # without the state dependence the same shape merges (StubSul
        # ignores contexts) - covered by test_same_branch_..._merges

    def test_deep_context_fingerprints_split(self):
        """Same branch from every 0- and 1-step state, different branch
        once TWO steps have run: the default (single-step) contexts
        merge the pair - the deep representative-execution residual -
        and context_depth=2 (every ordered pair as a fingerprint
        origin) splits it."""
        sul = DeepContextSul()
        shallow = MealyLearner(sul, AlphabetAbstraction(["a", "b", "s"]))
        h1 = shallow.hypothesis()
        self.assertEqual(h1["alphabet"]["a"], ["a", "b"])  # the residual
        deep = MealyLearner(sul, AlphabetAbstraction(["a", "b", "s"]),
                            context_depth=2)
        h2 = deep.hypothesis()
        self.assertEqual(h2["alphabet"]["a"], ["a"])
        self.assertEqual(h2["alphabet"]["b"], ["b"])

    def test_access_policy_teacher_fallback(self):
        """context_policy='access' uses the table's access sequences ONLY
        - stable under alphabet growth (the mutation-loop configuration)
        - so the member-driven opened state (reachable only through the
        non-representative 'open') is DISCLOSED, not caught: the pair
        merges, and the teacher (apply_counterexample) recovers the
        split. The division of labor, unit-pinned: fingerprints = branch
        evidence from discovered states; the teacher = observed
        behavioral divergence."""
        sul = ContextSul()
        learner = MealyLearner(sul, AlphabetAbstraction(
            ["open", "close", "a", "b"]), context_policy="access")
        h = learner.hypothesis()
        self.assertEqual(h["alphabet"]["a"], ["a", "b"])  # the residual
        self.assertTrue(learner.apply_counterexample(["a", "b"]))
        h2 = learner.hypothesis()
        cls_of = {s: c for c, ms in h2["alphabet"].items() for s in ms}
        self.assertNotEqual(cls_of["a"], cls_of["b"])  # teacher recovered

    def test_access_context_feedback(self):
        """context_policy='access' + hypothesis()'s feedback loop: the
        first refinement pass sees only the fresh state, but closure
        discovers access sequences and they are fed back - so a
        state-dependent split whose distinguishing state is reachable
        through a class REPRESENTATIVE is caught by fingerprints alone.
        The member-reachable complement is pinned one test up: when the
        flag-setter shares a class with an unsetting rep, access still
        merges and only the teacher recovers."""
        sul = RepReachableSul()
        learner = MealyLearner(sul, AlphabetAbstraction(
            ["a", "b", "end", "go"]), context_policy="access")
        h = learner.hypothesis()
        cls_of = {s: c for c, ms in h["alphabet"].items() for s in ms}
        self.assertEqual(h["alphabet"]["a"], ["a"])
        self.assertNotEqual(cls_of["a"], cls_of["b"])  # feedback split
        # outputs are state-independent for a/b, so the minimized
        # machine stays 1 state - the split lives in the ALPHABET
        # (the getmsg shape: 10 classes over a 1-state machine)
        self.assertEqual(len(h["states"]), 1)

    def test_abstraction_bookkeeping(self):
        ab = AlphabetAbstraction(["a", "b", "c"])
        self.assertEqual(ab.merge("a", "b"), "a")
        self.assertEqual(ab.classes, ["a", "c"])
        self.assertEqual(ab.members("a"), ["a", "b"])
        self.assertEqual(ab.class_of("b"), "a")
        self.assertEqual(ab.split("a", "b"), "a/b")
        self.assertEqual(ab.class_of("b"), "a/b")
        self.assertEqual(ab.split("a", "zz"), "a")   # unknown: no-op
        self.assertEqual(ab.split("c", "c"), "c")    # singleton: no-op
        self.assertEqual(ab.merge("a", "a"), "a")    # same class: no-op


class TestMealyTable(unittest.TestCase):

    def test_hypothesis_shape_and_minimization(self):
        sul = StatefulSul()
        learner = MealyLearner(sul, AlphabetAbstraction(["open", "close",
                                                         "ping"]))
        h = learner.hypothesis()
        # true minimal Mealy machine: closed-like (fresh == closed - the
        # immediate outputs agree on every class) + opened-like
        self.assertEqual(len(h["states"]), 2)
        self.assertGreaterEqual(h["state_count_raw"], len(h["states"]))
        opened_edge = [e for e in h["edges"]
                       if e["class"] == "open" and "opened" in e["output"]]
        # "opened" fires from the closed-like state only
        self.assertEqual(len(opened_edge), 1)
        targets = {e["to"] for e in opened_edge}
        self.assertEqual(len(targets), 1)
        target = targets.pop()
        loop = [e for e in h["edges"] if e["from"] == target
                and e["class"] == "open" and "already" in e["output"]]
        self.assertEqual(len(loop), 1)
        self.assertEqual(loop[0]["to"], target)
        # determinism: one edge per (from, class)
        pairs = [(e["from"], e["class"]) for e in h["edges"]]
        self.assertEqual(len(pairs), len(set(pairs)))
        # stable on re-emission, no further refinement
        q1 = h["membership_queries"]
        h2 = learner.hypothesis()
        self.assertEqual(len(h2["states"]), 2)
        self.assertIs(h2["abstraction_refined"], False)
        self.assertGreaterEqual(h2["membership_queries"], q1)

    def test_stale_class_id_in_E_pruned(self):
        """A class-level E suffix (consistency-grown) can reference a
        class id a later merge DELETES; _rep would pass the dead id
        through as a "concrete symbol" and the SUL KeyErrors - the
        compound split id 'alert/ctype=20/frag/mangle=zero' shape that
        killed the msgsock teacher-pass validation after 84 applied
        counterexamples. hypothesis() prunes stale ids from E/S/T;
        concrete-symbol suffixes (everything the teacher pins) always
        survive."""
        sul = StubSul(
            outcomes={"a": {"out": "oa"}, "b": {"out": "ob"},
                      "c": {"out": "oc"}},
            fingerprints={"a": (("k",), ("f",)), "b": (("k",), ("f",)),
                          "c": (("k2",), ("f2",))})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b", "c"]))
        learner.hypothesis()                    # a/b merged by fingerprints
        learner.abs.split("a", "b")             # compound id "a/b" exists
        learner.E.append(("a/b",))              # as _consistent would
        learner.T[((), ("a/b",))] = "stale"
        learner.abs.merge("a", "b")             # "a/b" is the absorbed id
        h = learner.hypothesis()                # old form: KeyError "a/b"
        self.assertNotIn(("a/b",), learner.E)
        self.assertEqual(len(h["alphabet"]), 2)  # a/b re-merged, c apart

    def test_hypothesis_alphabet_is_a_snapshot(self):
        """hypothesis()["alphabet"] must hand out COPIES, not the live
        member lists: the teacher pass (and any later refinement)
        mutates class_members in place, and a consumer holding the
        returned dict across teacher_pass()/apply_counterexample()
        would watch its "snapshot" shrink as classes split under it -
        found live by the fixed-point pass script, whose survivor
        sizes summed to 257 of 357 symbols."""
        sul = StubSul(
            outcomes={"a": {"out": "oa"}, "b": {"out": "ob"},
                      "c": {"out": "oc"}},
            fingerprints={"a": (("k",), ("f",)), "b": (("k",), ("f",)),
                          "c": (("k2",), ("f2",))})
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b", "c"]))
        h = learner.hypothesis()                # a/b one class, c apart
        self.assertEqual(len(h["alphabet"]), 2)
        snapshot = {c: list(m) for c, m in h["alphabet"].items()}
        merged = [c for c, m in h["alphabet"].items() if len(m) == 2][0]
        a, b = h["alphabet"][merged]
        learner.abs.split(a, b)                 # mutates the LIVE lists
        self.assertEqual({c: m for c, m in h["alphabet"].items()},
                         snapshot)  # the returned dict must NOT have moved


class TestLineTracer(unittest.TestCase):

    def _adapter(self, key_lines=None, handle=None):
        return SulAdapter(
            harness_factory=lambda: None,
            encode=lambda s, meta: s,
            handle=handle or (lambda h, s: _toy_branch(s.upper())),
            symbols={"a": {}, "b": {}},
            tracer=line_capture(only_files=["test_learner.py"],
                                only_functions=["_toy_branch"]),
            key_lines=key_lines)

    def test_scope_required(self):
        with self.assertRaises(ValueError):
            line_capture()

    def test_captures_branch_lines_and_key_positions(self):
        sul = self._adapter()
        key_a, full_a = sul.symbol_fingerprint("a")
        _key_b, full_b = sul.symbol_fingerprint("b")
        self.assertTrue(full_a)
        self.assertTrue(full_b)
        self.assertNotEqual(full_a, full_b)
        for i in full_a + full_b:
            self.assertTrue(i.startswith("test_learner.py:"))
        # the A-only line is the distinguishing key position; the barrier
        # level leads with the outcome emitter (the lattice: emitter <
        # key lines) - _toy_branch returns 0 for A, 3 for B
        key_ids = sorted(set(full_a) - set(full_b))
        self.assertEqual(len(key_ids), 1)
        barrier = self._adapter(key_lines=key_ids)
        k_a, _ = barrier.symbol_fingerprint("a")
        k_b, _ = barrier.symbol_fingerprint("b")
        self.assertEqual(k_a, ("out:0", key_ids[0]))
        self.assertEqual(k_b, ("out:3",))

    def test_empty_capture_never_merges(self):
        sul = self._adapter(handle=lambda h, s: None)
        _, full_a = sul.symbol_fingerprint("a")
        _, full_b = sul.symbol_fingerprint("b")
        self.assertEqual(full_a, ("no-trace",))
        self.assertEqual(full_b, ("no-trace",))

    def test_skip_functions_excludes_plumbing(self):
        """Plumbing inside a scoped FILE is excluded by name: its line
        trip counts scale with payload length (data, not branch) and
        interleaved trips defeat RLE - the msgsock pilot's recv lesson."""
        def plumbing(n):
            total = 0
            for _ in range(n):
                total += 1
            return total

        def entry(mode):
            x = 0
            if mode == "A":
                y = 2
            else:
                x = 3
            return x + plumbing(3 if mode == "A" else 2)

        def adapter(**kw):
            return SulAdapter(
                harness_factory=lambda: None,
                encode=lambda s, meta: s,
                handle=lambda h, s: {"out": entry(s.upper())},
                symbols={"a": {}, "b": {}},
                **kw)

        skipped = adapter(tracer=line_capture(
            only_files=["test_learner.py"], skip_functions=["plumbing"]))
        _, full_a = skipped.symbol_fingerprint("a")
        _, full_b = skipped.symbol_fingerprint("b")
        self.assertNotEqual(full_a, full_b)     # entry's branch visible

        noisy = adapter(tracer=line_capture(
            only_files=["test_learner.py"]))
        _, noisy_a = noisy.symbol_fingerprint("a")
        extra = set(noisy_a) - set(full_a)
        self.assertTrue(extra)                  # plumbing was in scope

        # every excluded line is a plumbing line, independently traced
        only_plumbing = adapter(tracer=line_capture(
            only_functions=["plumbing"]))
        _, plumb_lines = only_plumbing.symbol_fingerprint("a")
        self.assertTrue(extra.issubset(set(plumb_lines)))
        self.assertFalse(set(plumb_lines) & set(full_a))


class TestDispatchBudget(unittest.TestCase):
    """The count-field-lie watchdog: a wire-supplied COUNT can turn one
    dispatch into tens of millions of parser iterations (paramiko's
    _parse_ext_info under a mutated first body field - the OOM that
    killed the paramiko A/B). The budget converts the kill into the
    deterministic budget_exceeded outcome / canonical fingerprint."""

    @staticmethod
    def _wire(symbol, meta):
        return (2 ** 31).to_bytes(4, "big") if symbol == "bomb" \
            else b"\x00\x00\x00\x01"

    @classmethod
    def _toy_count_bomb(cls, wire):
        # _parse_ext_info in miniature: the parser TRUSTS the count
        n = int.from_bytes(wire[:4], "big")
        total = 0
        for _ in range(n):
            total += 1
        return {"out": "ran", "n": total}

    def _adapter(self, budget_seconds, traced=True):
        kw = {}
        if traced:
            kw["tracer"] = line_capture(
                only_files=["test_learner.py"],
                only_functions=["_toy_count_bomb"])
        return SulAdapter(
            harness_factory=lambda: None,
            encode=self._wire,
            handle=lambda h, w: self._toy_count_bomb(w),
            symbols={"bomb": {}, "ok": {}},
            budget_seconds=budget_seconds,
            **kw)

    def test_no_budget_completes_small_count(self):
        # "ok" carries count=1: fast, unaffected by the watchdog
        sul = self._adapter(5.0)
        self.assertEqual(sul.run_sequence(["ok"]),
                         [{"out": "ran", "n": 1}])
        key, full = sul.symbol_fingerprint("ok")
        self.assertEqual(key[0], "out:ran")

    def test_budget_kill_is_its_own_outcome(self):
        import time
        if not hasattr(signal, "SIGALRM"):
            self.skipTest("SIGALRM watchdog is POSIX-only")
        sul = self._adapter(0.3, traced=False)
        t0 = time.time()
        out = sul.run_sequence(["bomb"])
        self.assertLess(time.time() - t0, 5.0)
        self.assertEqual(out, [{"out": "budget_exceeded"}])

    def test_budget_kill_canonical_fingerprint_traced(self):
        import time
        if not hasattr(signal, "SIGALRM"):
            self.skipTest("SIGALRM watchdog is POSIX-only")
        sul = self._adapter(0.3)
        t0 = time.time()
        key, full = sul.symbol_fingerprint("bomb")
        self.assertLess(time.time() - t0, 5.0)
        # canonical, NOT the partial capture: where the watchdog lands
        # inside the loop is wall-clock-dependent, so a partial trace
        # would fingerprint nondeterministically
        self.assertEqual(key, ("out:budget_exceeded",))
        self.assertEqual(full, ("budget-exceeded",))

    def test_budget_bomb_never_merges_with_complete(self):
        from refinefsm.learner import _BUDGET_FULL
        if not hasattr(signal, "SIGALRM"):
            self.skipTest("SIGALRM watchdog is POSIX-only")
        sul = self._adapter(0.3)
        _, full_ok = sul.symbol_fingerprint("ok")
        _, full_bomb = sul.symbol_fingerprint("bomb")
        self.assertNotEqual(full_ok, full_bomb)
        self.assertEqual(full_bomb, _BUDGET_FULL)

    def test_budget_covers_prefix_steps(self):
        import time
        if not hasattr(signal, "SIGALRM"):
            self.skipTest("SIGALRM watchdog is POSIX-only")
        sul = self._adapter(0.3)
        t0 = time.time()
        key, _ = sul.symbol_fingerprint("ok", prefix=["bomb"])
        self.assertLess(time.time() - t0, 5.0)
        self.assertEqual(key[0], "out:ran")   # prefix kill, symbol ran

    def test_event_cap_bounds_capture(self):
        # memory backstop: appends stop at max_events, independent of
        # the wall-clock watchdog
        lines = []
        tracer = line_capture(only_files=["test_learner.py"],
                              only_functions=["_toy_count_bomb"],
                              max_events=5)
        sys.settrace(tracer(lines))
        try:
            self._toy_count_bomb((200).to_bytes(4, "big"))
        finally:
            sys.settrace(None)
        self.assertLessEqual(len(lines), 5)
        self.assertTrue(lines)                # it did capture some


class TestLoopsMode(unittest.TestCase):
    """full_mode='loops': a trusted-count loop whose body alternates
    lines defeats plain RLE (ABAB... has no consecutive duplicates),
    so every trip count becomes its own sequence-mode class - the
    paramiko _parse_ext_info count-family artifact. Collapsing
    adjacent repeated period blocks merges every trip count, while a
    branch difference INSIDE the loop body changes the block and
    stays split."""

    @staticmethod
    def _wire(symbol, meta):
        # count in wire[:4]; wire[4:5] flags a mid-loop branch
        n = {"c14": 14, "c15": 15, "c16": 16, "div": 15}[symbol]
        return n.to_bytes(4, "big") + (b"\x01" if symbol == "div" else b"")

    @classmethod
    def _toy_alt_loop(cls, wire):
        # _parse_ext_info in miniature, with the artifact's exact
        # shape: a two-line alternating body under a trusted count
        n = int.from_bytes(wire[:4], "big")
        divert = wire[4:5] == b"\x01"
        total = 0
        for _ in range(n):
            total += 1
            total ^= 1
            if divert:
                total = -total        # a REAL branch inside the body
        return {"out": "ran", "n": total}

    def _adapter(self, full_mode):
        return SulAdapter(
            harness_factory=lambda: None,
            encode=self._wire,
            handle=lambda h, w: self._toy_alt_loop(w),
            symbols={s: {} for s in ("c14", "c15", "c16", "div")},
            tracer=line_capture(only_files=["test_learner.py"],
                                only_functions=["_toy_alt_loop"]),
            full_mode=full_mode)

    def test_sequence_splits_trip_counts(self):
        # the artifact itself, live: three wires differing only in the
        # count are three sequence-mode fingerprints
        sul = self._adapter("sequence")
        fps = {s: sul.symbol_fingerprint(s)[1]
               for s in ("c14", "c15", "c16")}
        self.assertEqual(len(set(fps.values())), 3)

    def test_loops_merges_trip_counts(self):
        # the fix: same branches, one class, whatever the count
        sul = self._adapter("loops")
        fps = {s: sul.symbol_fingerprint(s)[1]
               for s in ("c14", "c15", "c16")}
        self.assertEqual(len(set(fps.values())), 1)

    def test_loops_keeps_midloop_branch_split(self):
        # the fix must not over-merge: a branch inside the body
        # changes the period block, and the split survives
        sul = self._adapter("loops")
        _, full_c15 = sul.symbol_fingerprint("c15")
        _, full_div = sul.symbol_fingerprint("div")
        self.assertNotEqual(full_c15, full_div)
        # ...under plain sequence too
        sul_seq = self._adapter("sequence")
        _, seq_c15 = sul_seq.symbol_fingerprint("c15")
        _, seq_div = sul_seq.symbol_fingerprint("div")
        self.assertNotEqual(seq_c15, seq_div)

    def test_collapse_periods_units(self):
        from refinefsm.learner import _collapse_periods
        AB = ("A", "B")
        self.assertEqual(_collapse_periods(AB * 3), AB)
        self.assertEqual(_collapse_periods(("A", "B", "C") * 2),
                         ("A", "B", "C"))
        self.assertEqual(_collapse_periods(("A", "B", "A", "B", "C")),
                         ("A", "B", "C"))
        self.assertEqual(_collapse_periods(("A", "B", "C")),
                         ("A", "B", "C"))      # aperiodic: unchanged
        self.assertEqual(_collapse_periods(()), ())
        # no adjacent duplicates survive a collapse into a neighbor
        self.assertEqual(_collapse_periods(("A", "B", "A", "B", "A")),
                         ("A", "B", "A"))

    def test_collapse_periods_large_run(self):
        """The real count-family scale (found live by the seven-wire
        verification): count=66051 is a ~132k-element post-RLE
        sequence, and the naive upward period scan (a p-length slice
        allocated per candidate) never finishes on it. The indexed
        candidate form must collapse it in test-visible time."""
        import time

        from refinefsm.learner import _collapse_periods
        AB = ("A", "B")
        # prologue + (AB)^66051 + epilogue - the traced shape of
        # ext_info/payload=4
        seq = ("P",) + AB * 66051 + ("E",)
        t0 = time.perf_counter()
        got = _collapse_periods(seq)
        dt = time.perf_counter() - t0
        self.assertEqual(got, ("P",) + AB + ("E",))
        self.assertLess(dt, 10.0)   # old form: effectively unbounded


class TestCeEGrowth(unittest.TestCase):
    """CE-driven E growth (open problem 6): the counterexample's tail
    joins E as CONCRETE-symbol columns, so the member-reachable state
    the teacher observed becomes a row difference and the machine
    follows the partition. Without it a split alone never shows p2."""

    def test_ce_tail_grows_the_machine(self):
        sul = PollutionSul()
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b", "c"]))
        h1 = learner.hypothesis()
        merged = [c for c, ms in h1["alphabet"].items()
                  if set(ms) == {"a", "b"}]
        self.assertEqual(len(merged), 1)          # a/b merged (fp-blind)
        outs1 = {e["output"] for e in h1["edges"]}
        self.assertTrue(any("p1" in o for o in outs1))  # rep a's drain
        self.assertFalse(any("p2" in o for o in outs1))  # b's NEVER is

        self.assertTrue(learner.apply_counterexample(["a", "b", "c"]))
        self.assertIn(("c",), learner.E)          # the CE tail, concrete
        self.assertIn(("b", "c"), learner.E)
        h2 = learner.hypothesis()
        cls_of = {s: c for c, ms in h2["alphabet"].items() for s in ms}
        self.assertNotEqual(cls_of["a"], cls_of["b"])   # sticky split
        outs2 = {e["output"] for e in h2["edges"]}
        self.assertTrue(any("p2" in o for o in outs2))  # the machine
        self.assertTrue(any("p1" in o for o in outs2))  # FOLLOWS: both
        # drains are machine edges now

    def test_ce_tail_survives_access_feedback(self):
        sul = PollutionSul()
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b", "c"]),
                               context_policy="access")
        learner.hypothesis()                      # the fp-blind merge
        self.assertTrue(learner.apply_counterexample(["a", "b", "c"]))
        self.assertIn(("c",), learner.E)
        h = learner.hypothesis()
        self.assertIn(("c",), learner.E)          # survived the relearn
        cls_of = {s: c for c, ms in h["alphabet"].items() for s in ms}
        self.assertNotEqual(cls_of["a"], cls_of["b"])
        self.assertTrue(any("p2" in e["output"] for e in h["edges"]))


class TestTeacherPass(unittest.TestCase):
    """The behavioral equivalence check: non-rep members executed
    concretely vs their representative, over access prefixes x
    suffixes. Divergence = counterexample (applied); clean = the
    partition is behaviorally real."""

    def test_teacher_pass_finds_member_divergence(self):
        sul = PollutionSul()
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b", "c"]))
        learner.hypothesis()                     # a/b merged (fp-blind)
        ces = learner.teacher_pass()
        self.assertEqual(len(ces), 1)
        self.assertEqual(ces[0], ["a", "b", "c"])  # rep, member, drain
        h = learner.hypothesis()
        cls_of = {s: c for c, ms in h["alphabet"].items() for s in ms}
        self.assertNotEqual(cls_of["a"], cls_of["b"])
        self.assertTrue(any("p2" in e["output"] for e in h["edges"]))

    def test_teacher_pass_clean_when_equivalent(self):
        # ContextSul with a/b ONLY: same OUTPUT everywhere (the branch
        # differs, behavior does not) - the pass finds nothing; the
        # merge is behaviorally real and survives the check
        sul = ContextSul()
        learner = MealyLearner(sul, AlphabetAbstraction(["a", "b"]))
        learner.hypothesis()
        self.assertEqual(learner.teacher_pass(), [])

    def test_teacher_pass_catches_output_divergent_merge(self):
        # the FULL ContextSul alphabet carries an output-divergent
        # fingerprint merge: open/close share the canned ("k",)
        # fingerprint but emit "opened"/"closed" - real SULs never do
        # this (the adapter's key level leads with out:<emitter>), and
        # the pass catches it exactly as it should
        sul = ContextSul()
        learner = MealyLearner(sul, AlphabetAbstraction(
            ["open", "close", "a", "b"]))
        learner.hypothesis()
        ces = learner.teacher_pass()
        self.assertTrue(ces)                     # found the wrong merge
        h = learner.hypothesis()
        cls_of = {s: c for c, ms in h["alphabet"].items() for s in ms}
        self.assertNotEqual(cls_of["open"], cls_of["close"])

    def test_teacher_pass_max_runs_stops_and_discloses(self):
        """max_runs: the cost-aware scan counts SUL runs, stops at the
        budget with the CEs found so far still applied, and
        self.last_pass discloses (runs, budget_hit) - the paramiko
        pass's cost contract. A generous cap reproduces the
        unrestricted result exactly."""
        learner = MealyLearner(PollutionSul(),
                               AlphabetAbstraction(["a", "b", "c"]))
        learner.hypothesis()
        full = learner.teacher_pass()
        self.assertEqual(full, [["a", "b", "c"]])   # the known CE
        self.assertFalse(learner.last_pass["budget_hit"])
        self.assertEqual(learner.last_pass["beyond"], [])

        stopped = MealyLearner(PollutionSul(),
                               AlphabetAbstraction(["a", "b", "c"]))
        stopped.hypothesis()
        ces = stopped.teacher_pass(max_runs=3)   # exactly the prelude
        self.assertEqual(ces, [])                # stopped before finding
        self.assertTrue(stopped.last_pass["budget_hit"])
        self.assertEqual(stopped.last_pass["runs"], 3)  # prelude only
        h = stopped.hypothesis()                 # nothing was applied
        cls_of = {s: c for c, ms in h["alphabet"].items() for s in ms}
        self.assertEqual(cls_of["a"], cls_of["b"])   # still merged

    def test_teacher_pass_skips_beyond_budget_pairs(self):
        """Members whose fresh outcome is budget_exceeded are not
        behaviorally observable; pairs where BOTH sides are beyond
        are skipped and DISCLOSED (self.last_pass["beyond"]) instead
        of comparing the canonical sentinel against itself - which is
        also what keeps a real budget class from costing five
        wall-clock seconds per scanned sequence."""
        sul = StubSul(
            outcomes={"a": {"out": "x"}, "b": {"out": "x"},
                      "z1": {"out": "budget_exceeded"},
                      "z2": {"out": "budget_exceeded"}},
            fingerprints={"a": (("k",), ("f",)), "b": (("k",), ("f",)),
                          "z1": (("kz",), ("fz",)),
                          "z2": (("kz",), ("fz",))})
        learner = MealyLearner(sul, AlphabetAbstraction(
            ["a", "b", "z1", "z2"]))
        h = learner.hypothesis()                 # {a,b} and {z1,z2}
        self.assertEqual(len(h["alphabet"]), 2)
        self.assertEqual(learner.teacher_pass(), [])   # a/b clean
        self.assertEqual(learner.last_pass["beyond"],
                         ["z1", "z2"])           # the disclosed skip
        self.assertFalse(learner.last_pass["budget_hit"])


class TestFullModes(unittest.TestCase):
    """The compacted-``full`` matrix: "set" is order-insensitive, "hash:N"
    is deliberately lossy, and the key barrier is LOAD-BEARING exactly
    when ``full`` is lossy (a wrong merge appears without it and is
    blocked with it)."""

    def _adapter(self, full_mode, key_lines=None, handle=None):
        return SulAdapter(
            harness_factory=lambda: None,
            encode=lambda s, meta: s,
            handle=handle or (lambda h, s: {"out": _toy_branch(s.upper())}),
            symbols={"a": {}, "b": {}},
            tracer=line_capture(only_files=["test_learner.py"],
                                only_functions=["_toy_branch"]),
            key_lines=key_lines,
            full_mode=full_mode)

    def _loop_adapter(self, full_mode):
        return SulAdapter(
            harness_factory=lambda: None,
            encode=lambda s, meta: s,
            handle=lambda h, s: {"out": _toy_loop(s.upper())},
            symbols={"a": {}, "b": {}},
            tracer=line_capture(only_files=["test_learner.py"],
                                only_functions=["_toy_loop"]),
            full_mode=full_mode)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            self._adapter("bitmap")

    def test_set_mode_ignores_loop_order(self):
        # _toy_loop: 3 vs 2 loop trips - different ORDER, same line SET
        loose = self._loop_adapter("set")
        _, full_a = loose.symbol_fingerprint("a")
        _, full_b = loose.symbol_fingerprint("b")
        self.assertEqual(full_a, full_b)          # set mode cannot see it
        exact = self._loop_adapter("sequence")
        _, seq_a = exact.symbol_fingerprint("a")
        _, seq_b = exact.symbol_fingerprint("b")
        self.assertNotEqual(seq_a, seq_b)         # sequence mode can

    def test_hash_blinding_wrong_merge_barrier_blocks(self):
        """hash:1 collapses EVERY symbol's full level into one bucket.
        A branch-distinct pair then WRONGLY merges - the AFL-bitmap risk
        made deterministic (% 1 == 0, salt-proof) - and the key barrier
        is what blocks exactly that merge. The pair shares ONE emitter
        on purpose: a different-emitter pair is now split by the
        emitter level of the barrier (the two emitter-union tests)."""
        def same_out(h, s):
            return {"out": "same", "val": _toy_branch(s.upper())}

        blinded = self._adapter("hash:1", handle=same_out)
        _, full_a = blinded.symbol_fingerprint("a")
        _, full_b = blinded.symbol_fingerprint("b")
        self.assertEqual(full_a, full_b)          # blind by construction
        h = MealyLearner(blinded,
                         AlphabetAbstraction(["a", "b"])).hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a", "b"]})   # wrong merge

        # the A-only line (sequence-mode set difference) as the barrier
        exact = self._adapter("sequence", handle=same_out)
        _, seq_a = exact.symbol_fingerprint("a")
        _, seq_b = exact.symbol_fingerprint("b")
        barrier_lines = sorted(set(seq_a) - set(seq_b))
        self.assertEqual(len(barrier_lines), 1)
        barrier = self._adapter("hash:1", key_lines=barrier_lines,
                                handle=same_out)
        k_a, _ = barrier.symbol_fingerprint("a")
        k_b, _ = barrier.symbol_fingerprint("b")
        self.assertEqual(k_a, ("out:same", barrier_lines[0]))
        self.assertEqual(k_b, ("out:same",))
        h2 = MealyLearner(barrier,
                          AlphabetAbstraction(["a", "b"])).hypothesis()
        self.assertEqual(h2["alphabet"], {"a": ["a"], "b": ["b"]})  # blocked

    def test_emitter_union_splits_keyempty_pair(self):
        """The barrier's emitter level: identical branches (hash:1-blind
        full, no key lines) but DIFFERENT emitters never merge - the
        paramiko hash:1 residual {disconnect, ext_info, newkeys}, where
        each symbol was key-empty for a different reason, closed by
        unioning the free, compaction-proof emitter into the barrier."""
        def branches(h, s):
            _toy_branch(s.upper())            # identical traced lines...
            return {"out": "oa" if s == "a" else "ob"}   # ...one diff

        sul = self._adapter("hash:1", handle=branches)
        _, full_a = sul.symbol_fingerprint("a")
        _, full_b = sul.symbol_fingerprint("b")
        self.assertEqual(full_a, full_b)          # full cannot see it
        h = MealyLearner(sul,
                         AlphabetAbstraction(["a", "b"])).hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a"], "b": ["b"]})

    def test_emitter_union_keeps_same_emitter_merge(self):
        """Same emitter + same branch = still one class: the union does
        not over-block (the data-only merge contract holds)."""
        def branches(h, s):
            _toy_branch(s.upper())
            return {"out": "same"}

        sul = self._adapter("hash:1", handle=branches)
        h = MealyLearner(sul,
                         AlphabetAbstraction(["a", "b"])).hypothesis()
        self.assertEqual(h["alphabet"], {"a": ["a", "b"]})


class OutputGapSul:
    """Immediate-output twin states (the OpenSSL 1.2 renego bug's unit
    twin): depth 1 and depth >=2 behave IDENTICALLY on every symbol
    except c (ACCEPT vs err). If E never holds the single-step suffix
    (c,), the two rows agree, the states merge, and the machine keeps
    ONE of the two c-outputs for both - reporting a transition the SUL
    never makes in one of the two states."""

    def __init__(self):
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += 1
        depth = 0
        obs = []
        for s in seq:
            if s == "a":
                depth += 1
                obs.append({"out": "a"})
            elif s == "c":
                obs.append({"out": "ACCEPT" if depth == 1 else "err"})
            else:
                obs.append({"out": "x"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        out = self.run_sequence([symbol])[-1]["out"]
        return (f"out:{out}",), (f"out:{out}",)


class TestStepSuffixSeeding(unittest.TestCase):

    def test_immediate_output_gap_splits_states(self):
        sul = OutputGapSul()
        h = MealyLearner(sul,
                         AlphabetAbstraction(["a", "c", "x"])).hypothesis()
        outs = [str(e["output"]) for e in h["edges"] if e["class"] == "c"]
        self.assertIn("ACCEPT", " ".join(outs))   # depth-1 state keeps it
        self.assertIn("err", " ".join(outs))      # depth>=2 keeps err
        self.assertGreaterEqual(len(h["states"]), 3)

    def test_seeding_is_idempotent_and_covers_all_classes(self):
        learner = MealyLearner(OutputGapSul(),
                               AlphabetAbstraction(["a", "c", "x"]))
        learner._seed_step_suffixes()
        first = list(learner.E)
        learner._seed_step_suffixes()
        self.assertEqual(first, learner.E)
        self.assertTrue(all((c,) in learner.E
                            for c in learner.abs.classes))


if __name__ == "__main__":
    unittest.main()
