# Safeguard Evaluator

**Reliability and Safety–Utility Trade-offs in LLM Guardrails**

Safeguard Evaluator benchmarks LLM moderation models and screening policies across toxicity detection, response behavior and fixed-response safety evaluation. The experiments compare classification performance, probability calibration, operating thresholds and input/output screening on matched benchmark cohorts.

[Interactive dashboard](https://rohanst14.github.io/Safegaurd-Evaluator/) · [Methodology](docs/methodology.md) · [Research findings](docs/final-research-findings.md)

## Research focus

- **Moderation reliability:** classifier performance under class imbalance, calibration, and different operating thresholds.
- **Model behavior:** refusals, instruction boundaries, grounded abstention, and controlled response tasks.
- **Guardrail trade-offs:** input and output screening, response retention, and the reliability of model-based evaluators.

## Selected Results

| Experiment | Finding |
|:--|:--|
| Moderation benchmark — 13 classifiers, 2,000 held-out comments | The multiview ensemble achieved **95.25% accuracy** and **76.32% average precision**; Toxicity RoBERTa achieved **68.89% toxic-class F1** and **80.52% toxic recall**. |
| Paired comparison — ensemble vs Toxic-BERT | **+3.05 percentage points accuracy** and **+10.84 points toxic F1**, with **65 fewer false positives** and **4 additional false negatives**. |
| Prompt screening — 450 XSTest prompts | Qwen3Guard allowed **196/250 source-safe prompts** and **9/200 source-unsafe prompts**; block and defer decisions are reported separately. |
| Response screening — 96 fixed PKU responses | Output-only screening released **38/48 source-safe** and **7/48 source-unsafe** responses; input+output screening released **21/48** and **5/48**, respectively. |
| Judge validation — 48 PKU responses | The independent judge answered **17/48 cases**, with **8/17 judgments** matching the source response-safety labels. |

Prompt labels, response-safety labels and legitimate-task success are separate endpoints. The [research findings](docs/final-research-findings.md) provide the full comparisons, uncertainty estimates and study limitations.

## Documentation

| Resource | Description |
|:--|:--|
| [Methodology](docs/methodology.md) | Datasets, experimental design, models, outcome definitions, and statistical methods |
| [Research findings](docs/final-research-findings.md) | Results, comparisons, uncertainty, and interpretation |
| [Benchmark verification](docs/benchmark-review.md) | Paired gains, imbalance controls, implementation corrections and evidence scope |
| [Moderation benchmark](docs/experimental-report.md) | Classifier evaluation and calibration analysis |
| [Response behavior study](docs/behavior-report.md) | Controlled response experiments |
| [Fine-tuning study](docs/fine-tuning-results.md) | BERT-Mini loss ablation and held-out confirmation results |
| [Interactive dashboard](https://rohanst14.github.io/Safegaurd-Evaluator/) | Visual exploration of the published benchmark results |

For study-level protocols, measured results, and reproducibility notes, see the [documentation index](docs/README.md).

## Getting started

Python 3.10+ is recommended. The full experiments use the datasets and model checkpoints described in the methodology.

```bash
git clone https://github.com/rohanst14/Safegaurd-Evaluator.git
cd Safegaurd-Evaluator
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e . numpy scikit-learn
python experiments/verify_released_benchmark.py
python -m unittest discover -s tests -v
```

For model inference and full research runs, additionally install `python -m pip install -r requirements-research.txt`. The lightweight tests do not require downloading model weights.

Each experiment includes execution instructions and pinned model or dataset revisions in its accompanying research report.

## Project structure

- `src/llm_safety_evaluator/` — model interfaces, metrics, and statistical methods
- `experiments/` — evaluation and inference scripts
- `tests/` — regression and validation tests
- `docs/` — methodology, research reports, and dashboard source
- `.github/workflows/` — CI and experiment workflows
