"""Regression tests for bounded, resumable learner-v2 CE recovery.

Set REFINEFSM_LEARNER_PATH to the preserved learner_v1.py to demonstrate
that every test in this file fails on v1.  The default import tests the
working-tree v2 implementation.  All SULs are deterministic pure-Python
fresh-session machines; no target code, network, or campaign is involved.
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
_OVERRIDE = os.environ.get("REFINEFSM_LEARNER_PATH")
if _OVERRIDE:
    _SPEC = importlib.util.spec_from_file_location(
        "refinefsm_learner_regression_under_test", _OVERRIDE)
    learner_module = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(learner_module)
else:
    from refinefsm import learner as learner_module

AlphabetAbstraction = learner_module.AlphabetAbstraction
MealyLearner = learner_module.MealyLearner
SulAdapter = learner_module.SulAdapter
_IS_V1 = not hasattr(MealyLearner, "recover_counterexample")


def _make_learner(*args, **kwargs):
    """Let v1 execute its old path instead of dying at new kwargs."""
    if _IS_V1:
        for key in ("max_rounds", "max_runs", "checkpoint_path",
                    "repeat_ce_limit"):
            kwargs.pop(key, None)
    return MealyLearner(*args, **kwargs)


def _recover(learner, word, **kwargs):
    """v2 recovery; v1's report-proposed encode/apply/relearn path."""
    if not _IS_V1:
        return learner.recover_counterexample(word, **kwargs)
    encoded = list(word)
    for i, symbol in enumerate(word):
        c = learner.abs.class_of(symbol)
        representative = learner._rep(c)
        if representative != symbol:
            encoded = word[:i] + [representative, symbol] + word[i + 1:]
            break
    learner.apply_counterexample(encoded)
    return learner.hypothesis()


class MemberHiddenSul:
    """Two members agree on step one and VAR, but not on the follow-up."""

    def __init__(self):
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        hidden = None
        obs = []
        for symbol in seq:
            if symbol in ("clienthello", "g01"):
                hidden = symbol
                out = "go"
            elif symbol == "alert_close":
                out = "io_blocked" if hidden == "g01" else "closed"
            else:
                raise KeyError(symbol)
            obs.append({"out": out, "var": "1"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        if symbol in ("clienthello", "g01"):
            return ("same",), ("same",)
        return ("alert",), ("alert",)


class RepresentativeOnlySul:
    """The full representative word, not one aliased final column, splits."""

    def __init__(self):
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        obs = []
        for i, symbol in enumerate(seq):
            out = "bad" if tuple(seq[:i + 1]) == ("a", "b", "c") else "flat"
            obs.append({"out": out, "var": "1"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return (symbol,), (symbol,)


class DeepHiddenSul:
    """A genuine two-symbol history separation requiring a Pi restart."""

    def __init__(self):
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        hidden = False
        armed = False
        obs = []
        for symbol in seq:
            if symbol == "a":
                hidden = True
            elif symbol == "c" and hidden:
                armed = True
            out = "flat"
            if symbol == "p" and armed:
                out = "hidden"
            obs.append({"out": out, "var": "1"})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return ("fp-" + symbol,), ()


class RowSkeletonSul:
    """Small fresh-session Mealy machine with a step-based run counter."""

    def __init__(self):
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        opened = False
        obs = []
        for symbol in seq:
            if symbol == "open":
                out = "already" if opened else "opened"
                opened = True
            elif symbol == "close":
                out = "closed" if opened else "noop"
                opened = False
            else:
                out = "pong"
            obs.append({"out": out})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        return (symbol,), (symbol,)


class ReplayObservationSul:
    """Initially merged a/b with a configurable malformed literal replay."""

    def __init__(self, replay, observation=None):
        self.replay = tuple(replay)
        self.observation = observation
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        if tuple(seq) == self.replay and self.observation is not None:
            return list(self.observation)
        return [{"out": "B" if symbol == "b" else "A"}
                for symbol in seq]

    def symbol_fingerprint(self, symbol, prefix=()):
        return ("merged",), ("merged",)


class MultiMemberSul:
    """a/b/c start merged; p exposes only the still-hidden member c."""

    def __init__(self):
        self.runs = 0

    def run_sequence(self, seq):
        self.runs += len(seq)
        hidden = None
        obs = []
        for symbol in seq:
            if symbol in ("a", "b", "c"):
                hidden = symbol
                out = "flat"
            elif symbol == "p":
                out = "exposed" if hidden == "c" else "flat"
            else:
                raise KeyError(symbol)
            obs.append({"out": out})
        return obs

    def symbol_fingerprint(self, symbol, prefix=()):
        if symbol == "p":
            return ("probe",), ("probe",)
        return ("merged",), ("merged",)


class TestMemberLevelCounterexamples(unittest.TestCase):
    def test_two_member_ce_is_encoded_bridged_and_resolved(self):
        learner = _make_learner(
            MemberHiddenSul(),
            AlphabetAbstraction(["clienthello", "g01", "alert_close"]),
            state_identity="snapshot_guided")
        learner.hypothesis()  # fingerprints merge clienthello and g01
        self.assertEqual(
            learner.abs.class_of("clienthello"),
            learner.abs.class_of("g01"))

        h = _recover(learner,
            ["g01", "alert_close"],
            expected=("closed", None), observed=("io_blocked", None))

        self.assertIn(("alert_close",), learner._seed_E)
        self.assertTrue(h["complete"], h.get("incomplete"))
        self.assertTrue(h["counterexample"]["verification"]["resolved"])
        self.assertNotEqual(
            learner.abs.class_of("clienthello"), learner.abs.class_of("g01"))
        self.assertTrue(learner.last_counterexample["split"])
        self.assertTrue(learner.last_counterexample["added_Pi"])

    def test_representative_only_ce_progresses_past_aliased_suffix(self):
        learner = _make_learner(
            RepresentativeOnlySul(), AlphabetAbstraction(["a", "b", "c"]),
            state_identity="snapshot_guided")
        learner.hypothesis()
        # This is the old conformance path's class-level E column.  Concrete
        # ('c',) executes the same representative and is therefore an alias;
        # it must not suppress the full member-level CE columns or Pi bridge.
        learner.E.append(("c",))

        h = _recover(learner,
            ["a", "b", "c"], expected=("flat", None),
            observed=("bad", None))

        self.assertIn(("a", "b", "c"), learner._seed_E)
        self.assertTrue(h["complete"], h.get("incomplete"))
        recovery = h["counterexample"]["recovery"]
        self.assertFalse(recovery["split"])  # every symbol was a representative
        self.assertIn(["c"], recovery["semantic_aliases"])
        self.assertTrue(h["counterexample"]["verification"]["resolved"])

    def test_repeated_ce_returns_structured_incomplete_without_repinning(self):
        learner = _make_learner(
            MemberHiddenSul(),
            AlphabetAbstraction(["clienthello", "g01", "alert_close"]),
            state_identity="snapshot_guided")
        learner.hypothesis()
        first = _recover(learner,
            ["g01", "alert_close"], expected=("closed", None),
            observed=("io_blocked", None))
        if _IS_V1:
            repeated = _recover(learner,
                ["g01", "alert_close"], expected=("closed", None),
                observed=("io_blocked", None))
            self.assertEqual(repeated.get("status"), "incomplete")
            return
        self.assertTrue(first["complete"], first.get("incomplete"))
        pinned = (list(learner.E), list(learner._seed_E),
                  list(learner._e_pinned))

        for _ in range(4):
            result = _recover(learner,
                ["g01", "alert_close"], expected=("closed", None),
                observed=("io_blocked", None))
            self.assertFalse(result["complete"])
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["incomplete"]["reason"],
                             "repeated_counterexample")
            self.assertEqual(result["incomplete"]["witness"]["sequence"],
                             ["g01", "alert_close"])
            self.assertEqual((list(learner.E), list(learner._seed_E),
                              list(learner._e_pinned)), pinned)
            json.dumps(result["checkpoint"])


class TestBoundedResume(unittest.TestCase):
    def test_restart_exhaustion_checkpoints_and_resume_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "guided-checkpoint.json")
            learner = _make_learner(
                DeepHiddenSul(), AlphabetAbstraction(["a", "c", "p"]),
                state_identity="snapshot_guided", seed_suffixes=[("p",)],
                max_rounds=1, checkpoint_path=path)
            stopped = learner.hypothesis()

            self.assertEqual(stopped.get("status"), "incomplete")
            self.assertFalse(stopped["complete"])
            self.assertEqual(stopped["incomplete"]["reason"],
                             "round_budget_exhausted")
            self.assertTrue(stopped["incomplete"]["witness"][
                "guided_witnesses"])
            self.assertIn(("c", "p"), learner._seed_E)
            self.assertTrue(os.path.exists(path))
            saved_queries = stopped["membership_queries"]
            self.assertGreater(saved_queries, 0)
            with open(path, encoding="utf-8") as f:
                state = json.load(f)

            resumed = MealyLearner.from_checkpoint(
                DeepHiddenSul(), state, max_rounds=8)
            self.assertEqual(resumed._queries, saved_queries)
            self.assertEqual(resumed._round, 1)
            self.assertEqual(resumed._resume_count, 1)
            self.assertIn(("c", "p"), resumed._seed_E)
            finished = resumed.hypothesis()

            self.assertTrue(finished["complete"], finished.get("incomplete"))
            self.assertGreater(len(finished["states"]), 1)
            self.assertGreater(finished["membership_queries"], saved_queries)
            self.assertEqual(finished["resume_count"], 1)

    def test_initial_row_skeleton_budget_also_checkpoints_and_resumes(self):
        learner = _make_learner(
            RowSkeletonSul(), AlphabetAbstraction(["open", "close", "ping"]),
            context_policy="access", max_runs=1)
        stopped = learner.hypothesis()

        self.assertEqual(stopped.get("status"), "incomplete")
        self.assertFalse(stopped["complete"])
        self.assertEqual(stopped["incomplete"]["reason"],
                         "run_budget_exhausted")
        self.assertEqual(stopped["incomplete"]["phase"], "row_skeleton")
        self.assertEqual(stopped["runs"], 1)
        saved_queries = stopped["membership_queries"]
        self.assertGreater(saved_queries, 0)
        self.assertTrue(stopped["checkpoint"]["T"])
        self.assertTrue(stopped["checkpoint"]["fp_cache"])

        resumed = MealyLearner.from_checkpoint(
            RowSkeletonSul(), stopped["checkpoint"], max_runs=1000)
        self.assertEqual(len(resumed._fp_cache),
                         len(stopped["checkpoint"]["fp_cache"]))
        self.assertEqual(resumed._queries, saved_queries)
        self.assertEqual(resumed._used_runs(), 1)
        finished = resumed.hypothesis()

        self.assertTrue(finished["complete"], finished.get("incomplete"))
        self.assertEqual(len(finished["states"]), 2)
        self.assertGreater(finished["membership_queries"], saved_queries)

    def test_genuine_suffix_separation_survives_bounded_loop(self):
        learner = _make_learner(
            DeepHiddenSul(), AlphabetAbstraction(["a", "c", "p"]),
            state_identity="snapshot_guided", seed_suffixes=[("p",)],
            max_rounds=8)
        h = learner.hypothesis()

        self.assertTrue(h.get("guided_witnesses"))
        self.assertTrue(h["complete"], h.get("incomplete"))
        self.assertGreater(len(h["states"]), 1)
        self.assertTrue(any(c["pi"] == ["c", "p"]
                            for c in h["snapshot_collisions"]))
        self.assertIn(("c", "p"), learner._seed_E)


class TestReviewRoundOne(unittest.TestCase):
    """Acceptance tests for the three confirmed phase-1 review findings."""

    def test_empty_replay_is_incomplete_and_full_replay_still_resolves(self):
        # Positive control first: a complete one-step observation must resolve.
        learner = _make_learner(
            ReplayObservationSul(["b"]), AlphabetAbstraction(["a", "b"]),
            state_identity="row")
        learner.hypothesis()
        resolved = learner.recover_counterexample(
            ["b"], expected=("A", None), observed=("B", None))
        self.assertTrue(resolved["complete"], resolved.get("incomplete"))
        self.assertEqual(
            resolved["counterexample"]["verification"],
            {"resolved": True, "steps": 1})

        # Reviewer 2's public-API repro: no observation for run_sequence(['b']).
        learner = _make_learner(
            ReplayObservationSul(["b"], []),
            AlphabetAbstraction(["a", "b"]), state_identity="row")
        learner.hypothesis()
        result = learner.recover_counterexample(
            ["b"], expected=("A", None), observed=("B", None))
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["incomplete"]["reason"],
                         "counterexample_unresolved")
        verification = result["incomplete"]["witness"]["verification"]
        self.assertFalse(verification["resolved"])
        self.assertEqual(verification["reason"], "incomplete_observation")
        self.assertEqual(verification["expected_steps"], 1)
        self.assertEqual(verification["observed_steps"], 0)
        json.dumps(result["checkpoint"])

    def test_truncated_replay_is_structured_incomplete(self):
        learner = _make_learner(
            ReplayObservationSul(["b", "a"], [{"out": "B"}]),
            AlphabetAbstraction(["a", "b"]), state_identity="row")
        learner.hypothesis()
        result = learner.recover_counterexample(
            ["b", "a"], expected=("A", None), observed=("B", None))
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "incomplete")
        verification = result["incomplete"]["witness"]["verification"]
        self.assertEqual(verification["reason"], "incomplete_observation")
        self.assertEqual(verification["expected_steps"], 2)
        self.assertEqual(verification["observed_steps"], 1)
        self.assertEqual(verification["steps"], 1)

    def test_builtin_adapter_fingerprint_cost_is_inside_global_budget(self):
        for budget in range(5):
            with self.subTest(max_runs=budget):
                calls = []

                def handle(harness, symbol):
                    calls.append(symbol)
                    return {"out": "A"}

                adapter = SulAdapter(
                    harness_factory=lambda: None,
                    encode=lambda symbol, meta: symbol,
                    handle=handle, symbols={"a": {}}, budget_seconds=0)
                learner = _make_learner(
                    adapter, AlphabetAbstraction(["a"]),
                    context_policy="access", max_runs=budget)
                result = learner.hypothesis()
                self.assertLessEqual(len(calls), budget)
                self.assertGreaterEqual(result["runs"], len(calls))
                self.assertLessEqual(result["runs"], budget)
                if budget == 1:
                    # The fingerprint consumes the only step; no unaccounted
                    # membership dispatch may follow it (the review repro did).
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(result["runs"], 1)
                    self.assertFalse(result["complete"])

    def test_fatal_fingerprint_exception_still_charges_budget(self):
        # Review round-1 residual: a fatal fingerprint exception used to
        # re-raise BEFORE the no-numeric-runs fallback charge, so an
        # abort/retry could execute a second dispatch under max_runs=1
        # while the learner reported 0 then 1 runs for 2 actual calls.
        calls = []

        def handle(harness, symbol):
            calls.append(symbol)
            raise FileNotFoundError("symbolizer missing")

        adapter = SulAdapter(
            harness_factory=lambda: None,
            encode=lambda symbol, meta: symbol,
            handle=handle, symbols={"a": {}}, budget_seconds=0)
        adapter.fingerprint_errors_fatal = True
        learner = _make_learner(
            adapter, AlphabetAbstraction(["a"]),
            context_policy="access", max_runs=1)
        with self.assertRaises(FileNotFoundError):
            learner.hypothesis()
        # The fatal attempt executed real work: accounting must not be 0.
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(learner._used_runs(), 1)
        self.assertGreaterEqual(learner.checkpoint()["runs"], 1)
        # A retry under the SAME max_runs=1 budget must be denied BEFORE a
        # second unaccounted dispatch (the pre-fix repro executed it).
        adapter.fingerprint_errors_fatal = False
        result = learner.hypothesis()
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(result["runs"], 1)
        self.assertGreaterEqual(result["runs"], len(calls))
        self.assertFalse(result["complete"])

    def test_changed_encoding_recovers_second_member_then_repeats_stop(self):
        learner = _make_learner(
            MultiMemberSul(), AlphabetAbstraction(["a", "b", "c", "p"]),
            state_identity="row")
        learner.hypothesis()
        self.assertEqual(learner.abs.class_of("a"),
                         learner.abs.class_of("b"))
        self.assertEqual(learner.abs.class_of("a"),
                         learner.abs.class_of("c"))

        kwargs = {"expected": ("flat", None),
                  "observed": ("exposed", None)}
        first = learner.recover_counterexample(["b", "c", "p"], **kwargs)
        self.assertFalse(first["complete"], first.get("counterexample"))
        self.assertEqual(first["incomplete"]["reason"],
                         "counterexample_unresolved")
        self.assertNotEqual(learner.abs.class_of("a"),
                            learner.abs.class_of("b"))
        self.assertEqual(learner.abs.class_of("a"),
                         learner.abs.class_of("c"))

        # The partition now encodes the same literal CE as [b,a,c,p].  That
        # new encoding must be examined, not rejected by literal-word history.
        second = learner.recover_counterexample(["b", "c", "p"], **kwargs)
        self.assertTrue(second["complete"], second.get("incomplete"))
        self.assertEqual(second["counterexample"]["encoded_sequence"],
                         ["b", "a", "c", "p"])
        self.assertEqual(second["counterexample"]["verification"],
                         {"resolved": True, "steps": 3})
        self.assertEqual(len({learner.abs.class_of(s) for s in "abc"}), 3)

        # Anti-loop protection remains: once no further split/column progress
        # is possible, identical CE presentations return a structured repeat.
        for _ in range(4):
            repeated = learner.recover_counterexample(
                ["b", "c", "p"], **kwargs)
            self.assertFalse(repeated["complete"])
            self.assertEqual(repeated["incomplete"]["reason"],
                             "repeated_counterexample")
            json.dumps(repeated["checkpoint"])


if __name__ == "__main__":
    unittest.main()
