"""Audit frozen FiQA test evidence after source-dev selection.

This is deliberately separate from checkpoint selection: test outcomes can
classify the evidence but can never change the selected checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def paired_ci(a: dict[str, float], b: dict[str, float], seed: int = 0) -> dict[str, object]:
    qids = sorted(set(a) & set(b))
    if len(qids) != len(a) or len(qids) != len(b):
        raise ValueError("paired source artifacts have different query IDs")
    delta = np.asarray([b[qid] - a[qid] for qid in qids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = np.empty(20_000, dtype=np.float64)
    for start in range(0, len(sampled), 1_000):
        indices = rng.integers(0, len(delta), size=(1_000, len(delta)))
        sampled[start:start + 1_000] = delta[indices].mean(axis=1)
    lo, hi = np.quantile(sampled, (0.025, 0.975))
    return {
        "n_queries": len(qids), "mean_delta_ndcg10": float(delta.mean()),
        "paired_bootstrap_samples": len(sampled), "seed": seed,
        "ci95": [float(lo), float(hi)],
        "ci_strictly_positive": bool(lo > 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/confirmatory/fiqa_source")
    args = ap.parse_args()
    root = Path(args.root)
    base = json.load((root / "test_baseline.json").open())
    np_result = json.load((root / "test_np_selected.json").open())
    if base["split"] != "test" or np_result["split"] != "test":
        raise ValueError("source evidence must use the frozen test split")
    np_audit = paired_ci(base["per_query"], np_result["per_query"], seed=0)
    payload: dict[str, object] = {
        "selection_artifact": "source_selection.json",
        "selection_was_source_dev_only": True,
        "test_changed_selection": False,
        "primary_metric": "nDCG@10",
        "criterion": "paired-bootstrap 95% CI lower bound > 0",
        "pretrained_metrics": base["metrics"],
        "np_metrics": np_result["metrics"],
        "np_minus_pretrained": np_audit,
        "np_source_status": (
            "confirmed_source_improvement" if np_audit["ci_strictly_positive"]
            else "unconfirmed_source_improvement"
        ),
    }
    mr_path = root / "test_mrtgt_selected.json"
    if mr_path.is_file():
        mr = json.load(mr_path.open())
        payload["mrtgt_metrics"] = mr["metrics"]
        payload["mrtgt_minus_pretrained"] = paired_ci(
            base["per_query"], mr["per_query"], seed=1,
        )
        payload["mrtgt_minus_np"] = paired_ci(
            np_result["per_query"], mr["per_query"], seed=2,
        )
    out = root / "source_test_evidence.json"
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, out)
    marker = (
        "SOURCE_TEST_CONFIRMED" if np_audit["ci_strictly_positive"]
        else "SOURCE_TEST_UNCONFIRMED"
    )
    (root / marker).touch()
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
