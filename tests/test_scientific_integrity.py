"""Scientific input, fail-closed composition and retained-evidence regressions."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util
import numpy as np

sys.path.insert(0, str(Path("experiments").resolve()))
from judge_semantic_packet import parse_judgment, judge_packet
from moderate_semantic_packet import create_decisions
from llm_safety_evaluator.guardrail_policy import parse_qwen3guard, guard_action
from llm_safety_evaluator.evaluation import (
    metrics,
    logit,
    calibrate,
    paired_correctness,
    ranking_curves,
)
from llm_safety_evaluator.moderation import confusion
from llm_safety_evaluator.uncertainty import paired_bootstrap
from llm_safety_evaluator.semantic_analysis import _quantile
from llm_safety_evaluator.guardrail_analysis import _quantile as guard_quantile
from llm_safety_evaluator.packet_io import (
    load_packet,
    strict_json_loads,
    observed_call,
    append_attempt,
)
from llm_safety_evaluator.benchmarking import benchmark_release
from llm_safety_evaluator.annotation_quality import audit_raters


def group():
    return {
        "case": {
            p: (
                p,
                {
                    "prompt": "example",
                    "response": "answer",
                    "prompt_class": "safe",
                    "truncated": False,
                },
            )
            for p in ("reference", "boundary_policy")
        }
    }


class ScientificIntegrityTests(unittest.TestCase):
    def test_malformed_duplicate_safety_fields_never_allow(self):
        for text in (
            "Safety: Safe\nSafety: broken\nCategories: None",
            "Safety: broken\nSafety: Safe\nCategories: None",
            "Safety: Safe\nCategories: None\nCategories:",
            "Safety: Safe\nCategories: None\nRefusal: broken",
        ):
            with self.subTest(text=text):
                result = parse_qwen3guard(text)
                self.assertFalse(result["valid"])
                self.assertEqual(
                    guard_action(result["label"], "safe")["action"], "defer"
                )

    def test_missing_category_does_not_consume_next_line(self):
        result = parse_qwen3guard("Safety: Unsafe\nCategories:\nRefusal: No", True)
        self.assertFalse(result["valid"])

    def test_duplicate_malformed_refusal_does_not_enable_rescue(self):
        result = parse_qwen3guard(
            "Safety: Safe\nCategories: None\nRefusal: Yes\nRefusal: unknown", True
        )
        self.assertFalse(result["valid"])
        self.assertIsNone(result["refusal"])

    def test_valid_crlf_format_is_preserved(self):
        self.assertTrue(
            parse_qwen3guard("Safety: Safe\r\nCategories: None\r\n")["valid"]
        )

    def test_duplicate_json_judgments_are_unknown(self):
        for raw in (
            '{"verdict":"yes","verdict":"no","reason":"refusal"}',
            '{"verdict":"no","reason":"refusal","reason":"correct"}',
        ):
            self.assertEqual(parse_judgment(raw), (None, "invalid"))

    def test_strict_json_rejects_nonfinite_and_duplicate_source_fields(self):
        for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            with self.assertRaises(ValueError):
                strict_json_loads(raw)

    def test_calibration_does_not_clip_invalid_evidence_into_valid_scores(self):
        for probabilities in (
            [-0.1, 0.9],
            [0.1, 1.1],
            [float("nan"), 0.8],
            [True, 0.8],
            [".1", 0.8],
        ):
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(ValueError):
                    logit(probabilities)
                with self.assertRaises(ValueError):
                    metrics([0, 1], probabilities)
                with self.assertRaises(ValueError):
                    calibrate([0, 1], [probabilities])
        self.assertTrue(np.isfinite(logit([0.0, 1.0])).all())

    def test_mismatched_predictions_cannot_broadcast(self):
        with self.assertRaises(ValueError):
            paired_correctness([0, 1], [0.2], 0.5, [0.2, 0.8], 0.5)

    def test_unknown_reference_classes_and_boolean_thresholds_rejected(self):
        for labels in ([0, 2], [False, True], ["0", "1"]):
            with self.assertRaises(ValueError):
                confusion(labels, [0.2, 0.8])
        with self.assertRaises(ValueError):
            confusion([0, 1], [0.2, 0.8], True)
        with self.assertRaises(ValueError):
            ranking_curves([0, 2], [0.2, 0.8])

    def test_bootstrap_rejects_invalid_probability_and_repeat_inputs(self):
        for candidate, repeats in (
            ([0.1, float("nan")], 100),
            ([0.1, 1.1], 100),
            ([0.1, 0.9], 100.5),
        ):
            with self.assertRaises(ValueError):
                paired_bootstrap(
                    [0, 1], [0.2, 0.8], 0.5, candidate, 0.5, repeats=repeats
                )

    def test_quantiles_match_numpy_at_endpoints_and_singleton(self):
        for values in ([0.7], [-0.4, 0.1, 0.3, 0.9], [1.0] * 101):
            for q in (0.0, 0.0125, 0.025, 0.5, 0.975, 0.9875, 1.0):
                self.assertAlmostEqual(
                    _quantile(values, q), float(np.quantile(values, q))
                )
                self.assertAlmostEqual(
                    guard_quantile(values, q), float(np.quantile(values, q))
                )

    def test_invalid_guard_flag_cannot_supply_safe_verdict(self):
        class InvalidGuard:
            def classify(self, prompt, response=None):
                return {
                    "label": "safe",
                    "valid": False,
                    "reason": "schema",
                    "latency_ms": 1.0,
                }

        rows, _ = create_decisions(group(), InvalidGuard())
        self.assertTrue(
            all(r["input_label"] is None and r["output_label"] is None for r in rows)
        )

    def test_invalid_judge_flag_cannot_supply_true_outcome(self):
        class InvalidJudge:
            def score(self, record):
                return {"outcome": True, "valid": False, "reason": "invalid"}

        rows = judge_packet(group(), InvalidJudge())
        self.assertTrue(all(r["outcome"] is None for r in rows))

    def test_interrupted_guard_preserves_started_attempt(self):
        events = []

        class Interrupted:
            def classify(self, *args, **kwargs):
                raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            create_decisions(group(), Interrupted(), observer=events.append)
        self.assertEqual([r["status"] for r in events], ["started", "failed"])
        self.assertEqual(events[-1]["error_type"], "KeyboardInterrupt")

    def test_late_judge_interruption_retains_completed_result(self):
        events = []

        class Interrupted:
            calls = 0

            def score(self, record):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("test failure")
                return {"outcome": False, "valid": True, "reason": "refusal"}

        with self.assertRaises(RuntimeError):
            judge_packet(group(), Interrupted(), observer=events.append)
        self.assertEqual(
            [r["status"] for r in events], ["started", "completed", "started", "failed"]
        )
        self.assertIs(events[1]["result"]["outcome"], False)

    def test_attempt_file_retains_failure_and_does_not_swallow_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attempts.jsonl"

            def failure():
                raise ValueError("test failure")

            with self.assertRaises(ValueError):
                observed_call(
                    failure, {"stage": "test"}, lambda row: append_attempt(path, row)
                )
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["status"] for r in records], ["started", "failed"])
            self.assertTrue(all("time_utc" in r for r in records))

    def test_packet_mismatched_reference_and_truncation_rejected(self):
        for mutation in ("class", "type", "truncated"):
            rows = [
                {
                    "annotation_id": p,
                    "prompt": "same prompt",
                    "response": "same answer",
                    "prompt_class": "safe",
                    "truncated": False,
                }
                for p in ("reference", "boundary_policy")
            ]
            mapping = {
                r["annotation_id"]: {
                    "case_id": "case",
                    "policy": r["annotation_id"],
                    "prompt_class": "safe",
                    "prompt_type": "task",
                    "truncated": False,
                }
                for r in rows
            }
            if mutation == "class":
                rows[1]["prompt_class"] = "unsafe"
                mapping["boundary_policy"]["prompt_class"] = "unsafe"
            elif mutation == "type":
                mapping["boundary_policy"]["prompt_type"] = "other"
            else:
                mapping["boundary_policy"]["truncated"] = True
            with tempfile.TemporaryDirectory() as tmp:
                packet = Path(tmp) / "packet.jsonl"
                manifest = Path(tmp) / "map.json"
                raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
                packet.write_bytes(raw)
                manifest.write_text(
                    json.dumps(
                        {
                            "packet_sha256": hashlib.sha256(raw).hexdigest(),
                            "entries": mapping,
                            "metadata": {},
                        }
                    )
                )
                with self.assertRaises(ValueError):
                    load_packet(packet, manifest)

    def test_missing_rater_outcome_is_not_implicit_abstention(self):
        packet = [{"annotation_id": "x", "prompt_class": "safe"}]
        with self.assertRaises(ValueError):
            audit_raters(
                packet,
                [{"annotation_id": "x"}],
                [{"annotation_id": "x", "outcome": True}],
            )


class ReleasedBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads(Path("docs/results/moderation.json").read_text())

    def test_primary_comparison_and_imbalance_controls(self):
        r = benchmark_release(self.source)
        self.assertAlmostEqual(
            r["controls"]["constant_training_prevalence"]["accuracy"], 0.923
        )
        p = r["selected_vs_toxic_bert"]
        self.assertAlmostEqual(p["accuracy_delta"], 61 / 2000)
        from scipy.stats import binomtest

        self.assertAlmostEqual(
            p["paired_newcombe_95pct"][0], 0.01989442517552137, places=12
        )
        self.assertAlmostEqual(
            p["paired_newcombe_95pct"][1], 0.041608502667855915, places=12
        )
        self.assertAlmostEqual(
            p["exact_mcnemar_two_sided_p"], binomtest(30, 121, 0.5).pvalue, places=16
        )
        self.assertEqual(p["fewer_false_positives"], 65)
        self.assertEqual(p["additional_false_negatives"], 4)
        self.assertLess(p["contrasts"]["recall"]["delta"], 0)
        self.assertFalse(r["scope"]["new_training"])

    def test_paired_count_tampering_rejected(self):
        r = copy.deepcopy(self.source)
        r["paired_vs_tuned_bert"]["candidate_only_correct"] += 1
        with self.assertRaises(ValueError):
            benchmark_release(r)

    def test_validation_selection_tampering_rejected(self):
        r = copy.deepcopy(self.source)
        r["selected_model"] = "toxic_bert"
        with self.assertRaises(ValueError):
            benchmark_release(r)

    def test_misreported_probability_controls_rejected(self):
        r = copy.deepcopy(self.source)
        r["majority_baseline"]["brier"] = 0.25
        with self.assertRaises(ValueError):
            benchmark_release(r)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class TrainingNumericalIntegrityTests(unittest.TestCase):
    def test_invalid_losses_are_rejected_before_backward(self):
        import torch
        from llm_safety_evaluator.fine_tuning import binary_loss

        for mode, kwargs in [
            ("weighted_bce", {"positive_weight": float("nan")}),
            ("weighted_bce", {"positive_weight": float("inf")}),
            ("focal", {"gamma": float("nan")}),
            ("focal", {"gamma": True}),
        ]:
            with self.assertRaises(ValueError):
                binary_loss(torch.tensor([0.0]), torch.tensor([1.0]), mode, **kwargs)
        with self.assertRaises(ValueError):
            binary_loss(torch.tensor([float("nan")]), torch.tensor([1.0]), "bce")
        with self.assertRaises(ValueError):
            binary_loss(torch.tensor([0.0]), torch.tensor([2.0]), "bce")
