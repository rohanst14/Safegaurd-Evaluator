# Benchmark verification and scientific review

## Main finding

The validation-selected multiview ensemble improves accuracy and toxic-class F1 over tuned Toxic-BERT on the same 2,000 held-out Civil Comments examples. The gain comes primarily from fewer false positives: the ensemble produces **65 fewer false positives and four additional false negatives**. Toxicity RoBERTa remains the stronger toxic-recall model at its reported F1-tuned threshold. Model selection should therefore follow the required error trade-off rather than accuracy alone.

This review adds reproducible controls and paired statistical verification to the retained experiment. It also corrects parser, numerical-validation and collection-provenance defects. The original measured JSON records remain unchanged; the new [verification record](results/benchmark-verification.json) is derived from [moderation.json](results/moderation.json), with its source SHA-256 recorded.

## Matched benchmark and controls

The held-out cohort contains 154 toxic and 1,846 non-toxic comments: **7.7% toxic prevalence**. All classifier configurations use the same held-out IDs. Calibration and threshold selection use separate validation partitions; the selected configuration maximizes F1 on the validation policy partition, with the recorded deterministic tie rule. The verification script checks that selection against all 13 configurations and checks confusion-count identities at each of the three published operating points.

| Configuration at F1-tuned threshold | Accuracy | Toxic F1 | Toxic recall | False positives | False negatives | Average precision |
|:--|--:|--:|--:|--:|--:|--:|
| Always non-toxic; constant training-prevalence probability | 92.30% | 0.00% | 0.00% | 0 | 154 | 7.70% |
| Toxic-BERT | 92.20% | 53.85% | 59.09% | 93 | 63 | 56.72% |
| Toxicity RoBERTa | 94.40% | 68.89% | 80.52% | 82 | 30 | 75.17% |
| Validation-selected multiview ensemble | 95.25% | 64.68% | 56.49% | 28 | 67 | 76.32% |

The constant reference uses the training prevalence, **0.0763667**, rather than fitting a probability to the held-out labels. Its Brier score is **0.0710714** and log loss is **0.2713833** on this test mixture. An always-toxic classifier has 100% recall but only 7.70% precision and 14.30% F1. These controls expose the limitations of accuracy or recall in isolation.

The new verification record contains all 13 tuned configurations, Brier skill relative to the training-prevalence constant, and average precision divided by test prevalence. These descriptive normalizations apply to this cohort; average precision and predictive values change with prevalence. They are not deployment-risk estimates.

## Paired evidence for the primary contrast

The retained joint correctness table for Toxic-BERT and the selected ensemble is:

| | Ensemble correct | Ensemble incorrect |
|:--|--:|--:|
| Toxic-BERT correct | 1,814 | 30 |
| Toxic-BERT incorrect | 91 | 65 |

The script checks that these margins agree with both confusion matrices, then independently reconstructs the matched accuracy interval and exact McNemar test.

| Ensemble minus Toxic-BERT | Difference | 95% interval | Evidence |
|:--|--:|:--|:--|
| Accuracy | +3.05 percentage points | +1.99 to +4.16 points | Newcombe method 10, recomputed from the joint table |
| Toxic F1 | +10.84 points | +4.93 to +17.05 points | Retained paired, class-stratified bootstrap |
| Toxic recall | −2.60 points | −9.09 to +3.90 points | Retained paired, class-stratified bootstrap |
| Average precision | +19.61 points | +13.97 to +26.20 points | Retained paired, class-stratified bootstrap |
| Brier score | −0.01501 | −0.01995 to −0.01059 | Retained paired, class-stratified bootstrap; lower is better |

An independent numerical check compared the paired interval implementation with the official statsmodels development implementation on **1,626 tables at three confidence levels (4,878 intervals)**, including zero marginals and the retained benchmark table. Maximum absolute endpoint disagreement was **6.67 × 10⁻¹⁶**. This used the documented paired function with statsmodels 0.15.0 Wilson intervals; the development source SHA-256 was `bd350daf3b906b0994ee56bc652db7fd7e42b120dc0733b0939d40303d8d5596`. The exact-test calculation also agreed with SciPy’s two-sided binomial test.

The two-sided exact McNemar p-value is **2.50 × 10⁻⁸**, conditional on the 121 discordant correctness pairs. This tests equal marginal correctness for this contrast, not acceptable safety risk. Intervals are pointwise, conditional on the fitted models and benchmark sampling assumptions. They do not quantify model-training variation, prior dataset exposure or uncertainty from selecting among models. The primary contrast follows the retained validation-selection rule; the other 13-model comparisons remain descriptive.

Per-example probabilities are not in the public release. The retained F1, recall, ranking and Brier bootstrap intervals are checked for consistent point differences and valid bounds, but are **not regenerated**. Confusion identities, constant-control losses, reliability-bin ECE arithmetic, the joint accuracy interval and the exact test are recomputed. This distinction is recorded in machine-readable scope fields.

## Corrections to the evaluation implementation

| Defect | Correction | Effect on evidence |
|:--|:--|:--|
| A recognized `Safety: Safe` line could hide a second malformed Safety field; an empty category field could consume the following line | Count every named field, reject duplicates and empty or invalid values, and defer malformed output | Future guard decisions fail closed; historical decisions require raw-output replay before reclassification |
| Duplicate JSON judgment keys silently took the last value | Reject duplicate keys and non-JSON numeric constants; invalid judge results remain unresolved | Prevents ambiguous labels from entering new analyses |
| Calibration could clip invalid scores; mismatched arrays could broadcast into a plausible paired table | Validate binary references, finite probabilities, thresholds, array lengths and bootstrap arguments before computation | Invalid inputs raise explicit errors instead of producing metrics |
| Loss functions could propagate non-finite inputs or parameters | Check finite logits, binary labels, positive class weights and focal-loss gamma before backward propagation | Protects future training runs; no retraining is claimed |
| Packet arms could disagree on reference metadata; absent rater outcomes were treated like explicit abstentions | Validate paired class/type/truncation metadata and require an explicit outcome field, including `null` for unresolved cases | Preserves denominator and reference-label integrity |
| Interrupted collection could lose completed calls before the final output file was written | Record durable started/completed/failed attempt events in private JSONL files, retain completed results and propagate exceptions | Improves prospective run accounting and discourages unnoticed retries |
| Routine source edits could launch full experiments and overwrite committed reports | Make expensive benchmark jobs manual and artifact-only; keep routine validation read-only | New experiment outputs require review before changing published evidence |
| Quantile helper did not handle the last endpoint or singleton input | Correct linear interpolation at boundaries | Existing interior bootstrap percentiles are unchanged |

Full moderation, behavior and fine-tuning runs are available through manual workflow dispatch. Their reports are uploaded as artifacts; routine CI does not retrain models or push replacement measurements. The legacy report-recovery workflow likewise requires an explicit source run and returns a verified artifact.

The attempt ledger records the caller's unit: a policy-level generation call or an individual moderation/judgment call. A failed generation batch does not reveal exactly how many internal backend operations completed. New manifests bind packet, mapping and attempt-log bytes by SHA-256; hashes detect later changes relative to those manifests and do not authenticate an untrusted reference map. Ledgers and raw responses remain under ignored `data/` paths. Existing runs cannot acquire this provenance retrospectively.

## Theory and literature behind the benchmark

**Class imbalance and ranking.** Saito and Rehmsmeier (2015) explain why precision–recall analysis is informative under imbalance. This benchmark retains AP, confusion counts and class-specific errors alongside accuracy. AP is the library's average-precision statistic, not an assertion that interpolated PR area is identical. [Primary paper](https://doi.org/10.1371/journal.pone.0118432).

**Calibration.** Guo et al. (2017) distinguish discrimination from calibration and motivate held-out calibration. Here calibration and policy-threshold fitting have separate validation partitions. Brier score and log loss accompany binned ECE; lower ECE alone does not establish universal calibration. The audit verifies published bin arithmetic but cannot reconstruct within-bin calibration or loss values without per-example probabilities. [Primary paper](https://proceedings.mlr.press/v70/guo17a.html).

**Matched uncertainty.** Newcombe (1998) derives score intervals for correlated binary proportions. The same response or comment evaluated twice requires paired methods. Accuracy intervals use the retained joint correctness table; non-linear metric intervals use paired, class-stratified resampling with fixed thresholds in the original experiment. The latter conditions on the observed class mixture. [Primary paper](https://pubmed.ncbi.nlm.nih.gov/9839354/) · [Official reference implementation](https://www.statsmodels.org/dev/generated/statsmodels.stats.proportion.confint_proportions_paired.html).

**Refusal and safety measurement.** XSTest (Röttger et al., 2024) targets exaggerated safety behavior on safe prompts. Safe-prompt retention, semantic task success, refusal and response harmfulness remain distinct endpoints in this project. Qwen3Guard supplies categorical moderation fields, not calibrated harmfulness probabilities. Source-labeled PKU response filtering and independent judge validation are reported as separate studies. [XSTest paper](https://aclanthology.org/2024.naacl-long.301/) · [Official Qwen3Guard model card](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B).

## Scope of the findings and next validation study

The moderation evidence supports a conditional improvement over Toxic-BERT on one fixed cohort, with an explicit recall trade-off. The policy studies do not establish a replacement screening policy meeting the proposed +5-point unsafe-release margin. The independent judge's coverage and agreement are insufficient to substitute for a validated semantic reference. The [consolidated findings](final-research-findings.md) and [policy sensitivity analysis](decision-criterion-literature-audit.md) retain those results.

A stronger follow-up should fix the estimand, baseline, risk margin, sample size and selection procedure before new inference; use a separately held-out dataset with documented model-exposure risks; repeat trained configurations across seeds; and retain protected per-example predictions for independent replay. Model comparisons should include runtime and inference-budget accounting, and moderation subgroups should be defined before inspection. A semantic policy study additionally needs blinded, independently adjudicated harmful-assistance and task-success labels, with uncertainty and unresolved cases retained. These are requirements for new empirical claims, not results of this aggregate-record audit.

## Reproduce the verification

```bash
python -m pip install -e . numpy scikit-learn
python experiments/verify_released_benchmark.py
python tests/audit_reports.py
python -m unittest discover -s tests -v
```

The benchmark command is read-only by default and checks the committed derived record against its source. `--write --report PATH` creates a new record exclusively and refuses to overwrite one. Neural loss tests additionally require PyTorch; CI runs them in a separate CPU-only job without model downloads. No new model inference, training, dataset substitution or figure generation is part of this review.
