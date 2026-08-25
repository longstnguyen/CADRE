"""Freeze one FiQA source checkpoint using official validation only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/confirmatory/fiqa_source")
    ap.add_argument("--source", default="fiqa")
    ap.add_argument("--checkpoint_prefix", default="ft_fiqa_np")
    ap.add_argument(
        "--lrs", default="lr1e6=1e-6,lr3e6=3e-6,lr1e5=1e-5",
        help="comma-separated tag=value candidates",
    )
    ap.add_argument("--epochs", default="1,2,3,4")
    args = ap.parse_args()
    root = Path(args.root)
    baseline = json.load((root / "dev_baseline.json").open())
    candidates = []
    lr_candidates = []
    for item in args.lrs.split(","):
        tag, raw = item.split("=", 1)
        lr_candidates.append((tag, float(raw)))
    epochs = [int(value) for value in args.epochs.split(",")]
    if not lr_candidates or not epochs or any(epoch <= 0 for epoch in epochs):
        raise ValueError("selection candidates must be non-empty and epochs positive")
    for tag, lr in lr_candidates:
        for epoch in epochs:
            result_path = root / f"dev_np_{tag}_epoch{epoch}.json"
            checkpoint = root / f"{args.checkpoint_prefix}_{tag}_epoch{epoch}.pt"
            result = json.load(result_path.open())
            if (
                result["split"] != "validation"
                or result["n_queries"] != baseline["n_queries"]
            ):
                raise ValueError(f"invalid validation artifact: {result_path}")
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            candidates.append({
                "tag": tag, "lr": lr, "epoch": epoch,
                "checkpoint": str(checkpoint), "validation": result["metrics"],
            })

    # Precommitted lexicographic rule: primary nDCG@10, secondary MAP@100,
    # then prefer the earlier checkpoint. No target-language metric is read.
    selected = max(
        candidates,
        key=lambda row: (
            row["validation"]["nDCG@10"],
            row["validation"]["MAP@100"],
            -row["epoch"],
        ),
    )
    baseline_metrics = baseline["metrics"]
    accepted = selected["validation"]["nDCG@10"] > baseline_metrics["nDCG@10"]
    payload = {
        "source": args.source,
        "selection_split": f"official {args.source} validation",
        "target_metrics_read": False,
        "rule": "max nDCG@10; tie max MAP@100; tie earliest epoch",
        "baseline": baseline_metrics,
        "candidates": candidates,
        "selected": selected,
        "status": "dev_selected_candidate" if accepted else "rejected_no_dev_gain",
        "test_evaluated_at_selection": False,
    }
    out = root / "source_selection.json"
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, out)
    (root / ("DEV_SELECTED" if accepted else "DEV_REJECTED")).touch()
    print(json.dumps({"status": payload["status"], "selected": selected}, indent=2))


if __name__ == "__main__":
    main()
