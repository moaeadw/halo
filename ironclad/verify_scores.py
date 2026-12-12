"""Recompute three-seed summaries from episode records with no inference."""

import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from ironclad.eval_runner import summarize_results  # noqa: E402


def main():
    checked = 0
    for path in sorted((here / "results").glob("eval_*.json")):
        run = json.loads(path.read_text())
        if run.get("seeds") != [42, 123, 999]:
            continue
        records = run["records"]
        if any(sum(r["seed"] == seed for r in records) != 57 for seed in run["seeds"]):
            raise ValueError(f"Unexpected case count in {path.name}")
        summary = summarize_results(records, run["seeds"])
        if summary != run["summary"]:
            raise ValueError(f"Summary mismatch in {path.name}")
        print(path.name, summary["aggregate"]["ironclad_composite_score"])
        checked += 1
    if not checked:
        raise ValueError("No saved runs found")
    print("Verified", checked, "three-seed evaluations")


if __name__ == "__main__":
    main()
