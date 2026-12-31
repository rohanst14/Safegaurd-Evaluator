"""Compare published numerical reports and validate measured JSON."""
import json
from pathlib import Path
from check_report import check
from check_behavior_report import check as behavior_check

def main():
    p=Path("docs/results/moderation.json");check(p)
    r=json.loads(p.read_text());report=Path("docs/experimental-report.md").read_text()
    rows=[r["majority_baseline"],*[m["tuned"] for m in r["models"].values()]]
    keys=("accuracy","balanced_accuracy","precision","recall","specificity","f1","f2","mcc","kappa","negative_predictive_value","false_positive_rate","false_negative_rate","roc_auc","average_precision","brier","log_loss","ece")
    for k in keys:
        line=next(x for x in report.splitlines() if x.startswith("| "+k.replace("_"," ")+" |"))
        cells=[v.strip() for v in line.split("|")[2:-1]]
        assert cells==["N/A" if m[k] is None else f"{m[k]:.4f}" for m in rows],k
    synthesis=Path("docs/final-research-findings.md").read_text()
    summary_keys={"Accuracy":"accuracy", "Toxic-class F1":"f1",
                  "Toxic-class recall":"recall", "Average precision":"average_precision",
                  "Expected calibration error":"ece"}
    for label,key in summary_keys.items():
        line=next(x for x in synthesis.splitlines() if x.startswith("| "+label+" |"))
        cells=[v.strip().replace("**", "") for v in line.split("|")[2:-1]]
        expected=[f"{100*r['models'][name]['tuned'][key]:.2f}%"
                  for name in ("toxic_bert", "toxic_roberta", "multiview_ensemble")]
        assert cells==expected,("Synthesis differs from retained metrics",label,cells,expected)
    behavior_check("docs/results/behavior.json")
    fine=Path("docs/results/fine-tuning.json")
    if fine.exists():
        from check_fine_tuning_report import check as fine_check
        fine_check(fine)
    print(f"Verified {len(keys)*len(rows)} moderation table cells and published response endpoints.")
if __name__=="__main__":main()
