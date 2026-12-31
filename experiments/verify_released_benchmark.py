"""Read-only benchmark verification; explicitly create a new derived record with --write."""

import argparse
import hashlib
import json
from pathlib import Path
from llm_safety_evaluator.benchmarking import benchmark_release
from llm_safety_evaluator.packet_io import strict_json_loads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path, default=Path("docs/results/moderation.json")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("docs/results/benchmark-verification.json")
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    result = benchmark_release(strict_json_loads(raw))
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    if args.write:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    elif strict_json_loads(args.report.read_text()) != result:
        raise ValueError(
            "Derived benchmark verification differs from retained evidence"
        )
    print(
        json.dumps(
            {
                "verified_models": len(result["models"]),
                "cohort": result["cohort"],
                "selected_vs_toxic_bert": result["selected_vs_toxic_bert"],
            }
        )
    )


if __name__ == "__main__":
    main()
