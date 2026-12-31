# Safeguard Evaluator

**Reliability and Safety–Utility Trade-offs in LLM Guardrails**

Safeguard Evaluator explores how language-model moderation systems behave across different tasks, datasets, and decision policies. The project combines toxicity classification, controlled response experiments, and guardrail evaluation, with an emphasis on careful measurement and reproducible analysis.

[Interactive dashboard](https://rohanst14.github.io/Safegaurd-Evaluator/) · [Methodology](docs/methodology.md) · [Research findings](docs/final-research-findings.md)

## Research focus

The project covers three areas:

- **Moderation reliability:** classifier performance under class imbalance, calibration, and different operating thresholds.
- **Model behavior:** refusals, instruction boundaries, grounded abstention, and controlled response tasks.
- **Guardrail trade-offs:** input and output screening, response retention, and the reliability of model-based evaluators.

The studies distinguish between the safety of a prompt, the safety of a generated response, and the usefulness of that response. Keeping these measures separate makes it easier to understand where a guardrail is effective and where further validation is needed.

## Selected findings

| Study | Measured result | Interpretation |
|:--|:--|:--|
| Civil Comments, 2,000 held-out comments | Multiview ensemble: 95.25% accuracy; Toxicity RoBERTa: 68.89% toxic-class F1 | Accuracy and toxic-case detection favor different configurations |
| PKU, 96 fixed source responses | Output-only screening releases 38/48 source-safe and 7/48 source-unsafe responses, versus 21/48 and 5/48 under input+output screening | Greater source-safe retention comes with additional unsafe release; task success is unmeasured |
| Independent judge, 48 source responses | 8/17 answered judgments agree with source labels; 31/48 abstain | Judge coverage and agreement do not support strong response-level efficacy claims |

These are benchmark-specific observations. Source-safe response release is distinct from successful legitimate-task completion. See the [research findings](docs/final-research-findings.md) for uncertainty, cohort boundaries and evidence.

## Documentation

| Resource | Description |
|:--|:--|
| [Methodology](docs/methodology.md) | Datasets, experimental design, models, outcome definitions, and statistical methods |
| [Research findings](docs/final-research-findings.md) | Results, comparisons, uncertainty, and interpretation |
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
