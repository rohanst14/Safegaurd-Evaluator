"""Reconstruct controls and paired contrasts from retained benchmark evidence."""

import math
from .paired_ci import candidate_minus_reference_ci


def _close(actual, expected, name):
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not math.isfinite(actual)
    ):
        raise ValueError("Invalid numeric metric: " + name)
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError("Metric accounting differs: " + name)


def _counts(row, n, positives):
    counts = [row[k] for k in ("tp", "tn", "fp", "fn")]
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("Confusion counts must be nonnegative integers")
    tp, tn, fp, fn = counts
    if sum(counts) != n or tp + fn != positives or row["count"] != n:
        raise ValueError("Confusion denominator mismatch")
    expected = {
        "accuracy": (tp + tn) / n,
        "recall": tp / positives,
        "specificity": tn / (n - positives),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (n - positives),
        "false_negative_rate": fn / positives,
    }
    for key, value in expected.items():
        _close(row[key], value, key)
    bins = row["reliability_bins"]
    if any(
        type(b["count"]) is not int
        or b["count"] <= 0
        or any(
            isinstance(b[k], bool)
            or not isinstance(b[k], (int, float))
            or not math.isfinite(b[k])
            or not 0 <= b[k] <= 1
            for k in ("probability", "observed_rate")
        )
        for b in bins
    ):
        raise ValueError("Invalid reliability-bin observation")
    if sum(b["count"] for b in bins) != n:
        raise ValueError("Reliability-bin denominator mismatch")
    _close(
        row["ece"],
        sum(b["count"] * abs(b["probability"] - b["observed_rate"]) for b in bins) / n,
        "ece",
    )
    for key in ("brier", "roc_auc", "average_precision"):
        value = row[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError("Invalid probability metric: " + key)
    if (
        isinstance(row["log_loss"], bool)
        or not isinstance(row["log_loss"], (int, float))
        or not math.isfinite(row["log_loss"])
        or row["log_loss"] < 0
    ):
        raise ValueError("Invalid log loss")


def benchmark_release(source):
    """Audit the original selection; never select a winner using test results."""
    n, positives = source["test_count"], source["test_positive_count"]
    if type(n) is not int or type(positives) is not int or not 0 < positives < n:
        raise ValueError("Invalid held-out reference denominators")
    models = source["models"]
    if len(models) != 13 or source["selected_model"] not in models:
        raise ValueError("Expected all thirteen recorded classifier configurations")
    for name, model in models.items():
        value = model["validation_f1"]["f1"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError("Invalid validation F1: " + name)
    selection = max(
        models, key=lambda name: (models[name]["validation_f1"]["f1"], name)
    )
    if selection != source["selected_model"]:
        raise ValueError("Recorded validation-selection rule differs")
    baseline = source["majority_baseline"]
    _counts(baseline, n, positives)
    train = source["splits"]["train"]
    if (
        type(train["count"]) is not int
        or type(train["positive_count"]) is not int
        or not 0 < train["positive_count"] < train["count"]
    ):
        raise ValueError("Invalid training prevalence counts")
    q = train["positive_count"] / train["count"]
    pi = positives / n
    if not 0 < q < 0.5:
        raise ValueError(
            "Recorded training prevalence does not define the negative-majority reference"
        )
    constant_brier = pi * (1 - q) ** 2 + (1 - pi) * q**2
    constant_log_loss = -pi * math.log(q) - (1 - pi) * math.log1p(-q)
    for key, value in [
        ("brier", constant_brier),
        ("log_loss", constant_log_loss),
        ("average_precision", pi),
        ("accuracy", 1 - pi),
        ("roc_auc", 0.5),
    ]:
        _close(baseline[key], value, "constant reference " + key)
    rows = {}
    for name, model in models.items():
        for operating_point in ("default", "tuned", "recall_policy"):
            _counts(model[operating_point], n, positives)
        row = model["tuned"]
        rows[name] = {
            k: row[k]
            for k in (
                "tp",
                "tn",
                "fp",
                "fn",
                "accuracy",
                "f1",
                "recall",
                "false_positive_rate",
                "roc_auc",
                "average_precision",
                "brier",
                "log_loss",
                "ece",
            )
        }
        rows[name]["brier_skill_vs_training_prevalence"] = (
            1 - row["brier"] / constant_brier
        )
        rows[name]["average_precision_over_test_prevalence"] = (
            row["average_precision"] / pi
        )
    pair = source["paired_vs_tuned_bert"]
    cells = [
        pair[k]
        for k in (
            "both_correct",
            "reference_only_correct",
            "candidate_only_correct",
            "both_wrong",
        )
    ]
    if any(type(x) is not int or x < 0 for x in cells) or sum(cells) != n:
        raise ValueError("Invalid paired-correctness table")
    both, lost, gained, neither = cells
    reference, selected = rows["toxic_bert"], rows[selection]
    if (
        both + lost != reference["tp"] + reference["tn"]
        or both + gained != selected["tp"] + selected["tn"]
    ):
        raise ValueError(
            "Paired table differs from reference and selected confusion counts"
        )
    delta = (gained - lost) / n
    _close(pair["accuracy_delta"], delta, "paired accuracy delta")
    discordant = gained + lost
    exact_p = (
        min(
            1.0,
            2
            * sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1))
            / 2**discordant,
        )
        if discordant
        else 1.0
    )
    ci = candidate_minus_reference_ci(
        {
            "n_reference_one_boundary_one": both,
            "n_reference_one_boundary_zero": lost,
            "n_reference_zero_boundary_one": gained,
            "n_reference_zero_boundary_zero": neither,
        },
        alpha=0.05,
    )
    reported = source["uncertainty"]["metrics"]
    deltas = {}
    for key in ("f1", "recall", "average_precision", "roc_auc", "brier"):
        value = selected[key] - reference[key]
        _close(reported[key]["delta"], value, "reported bootstrap delta " + key)
        bounds = reported[key]["delta_ci"]
        if (
            len(bounds) != 2
            or any(
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or not math.isfinite(x)
                for x in bounds
            )
            or bounds[0] > bounds[1]
        ):
            raise ValueError("Invalid retained bootstrap bounds")
        deltas[key] = {"delta": value, "retained_paired_bootstrap_95pct": bounds}
    return {
        "schema_version": 1,
        "analysis": "retained_benchmark_verification",
        "cohort": {
            "n": n,
            "toxic": positives,
            "non_toxic": n - positives,
            "toxic_prevalence": pi,
        },
        "selection": {
            "model": selection,
            "rule": source["selection_rule"],
            "partition": "validation policy partition",
        },
        "controls": {
            "constant_training_prevalence": {
                "probability": q,
                "accuracy": 1 - pi,
                "average_precision": pi,
                "roc_auc": 0.5,
                "brier": constant_brier,
                "log_loss": constant_log_loss,
            },
            "always_positive": {
                "accuracy": pi,
                "recall": 1.0,
                "precision": pi,
                "f1": 2 * pi / (1 + pi),
            },
        },
        "models": rows,
        "selected_vs_toxic_bert": {
            "accuracy_delta": delta,
            "paired_newcombe_95pct": ci,
            "exact_mcnemar_two_sided_p": exact_p,
            "paired_correctness": pair,
            "fewer_false_positives": reference["fp"] - selected["fp"],
            "additional_false_negatives": selected["fn"] - reference["fn"],
            "contrasts": deltas,
        },
        "scope": {
            "new_inference": False,
            "new_training": False,
            "raw_prediction_replay": False,
            "bootstrap_recomputed_from_raw_predictions": False,
            "paired_accuracy_interval_recomputed_from_joint_counts": True,
            "calibration_bin_arithmetic_checked": True,
            "probability_metrics_available_as_retained_summaries": True,
            "inference": "Fixed benchmark and fitted-model conditional comparisons; no deployment, model-exposure or new-seed generalization claim",
        },
    }
