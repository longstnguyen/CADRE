"""Select WiSE-FT alpha using official FiQA validation and nothing else."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/confirmatory/fiqa_related")
    args = parser.parse_args()
    root = Path(args.root)
    manifest = json.load((root / "wise_s0_manifest.json").open())
    candidates = []
    for item in manifest["checkpoints"]:
        alpha = float(item["alpha"])
        tag = f"a{round(alpha * 10):02d}"
        result_path = root / f"dev_wise_s0_{tag}.json"
        result = json.load(result_path.open())
        if result["split"] != "validation" or result["n_queries"] != 500:
            raise ValueError(f"invalid source validation result: {result_path}")
        candidates.append({
            "alpha": alpha,
            "checkpoint": item["path"],
            "validation": result["metrics"],
        })
    selected = max(
        candidates,
        key=lambda row: (
            row["validation"]["nDCG@10"],
            row["validation"]["MAP@100"],
            row["alpha"],
        ),
    )
    payload = {
        "method": "WiSE-FT",
        "selection_split": "official FiQA validation",
        "target_metrics_read": False,
        "rule": "max nDCG@10; tie max MAP@100; tie larger alpha",
        "candidates": candidates,
        "selected": selected,
        "test_evaluated_at_selection": False,
    }
    path = root / "wise_s0_selection.json"
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, path)
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
