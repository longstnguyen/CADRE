"""Held-out label-free representation drift for the frozen FiQA panel.

The monitor uses MIRACL passages after the first 5,000 items in each language;
MRtgt training anchors came only from the first 3,000. Retrieval labels are
joined only after every drift value has been computed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from cadre import DenseRetriever
from cadre.data import load_miracl_corpus
from cadre.eval import _encode_all
from fiqa_analyze_locked_panel import (
    SEEDS,
    SOURCE,
    TARGET_LANGS,
    load,
    source_path,
    target_path,
)

BACKBONE = "intfloat/multilingual-e5-base"
TAGS = ("np", "mrtgt", "wise", "l2sp1", "lora64", "freeze10", "mkd1", "lancer1")


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def correlation(x: list[float], y: list[float], rank: bool = False) -> float | None:
    if len(x) < 3:
        return None
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if rank:
        xa, ya = ranks(xa), ranks(ya)
    if xa.std() == 0 or ya.std() == 0:
        return None
    return float(np.corrcoef(xa, ya)[0, 1])


def checkpoint_from_source_result(tag: str, seed: int) -> str:
    result = load(source_path(tag, seed))
    checkpoint = result["checkpoint"]
    if checkpoint.get("kind") != "checkpoint_file":
        raise ValueError(f"{tag}/seed{seed} is not a checkpoint file")
    path = checkpoint["path"]
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return path


def strict_load(model: DenseRetriever, checkpoint: str) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.validate_checkpoint(payload)
    model.encoder.load_state_dict(payload["encoder"], strict=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_passages", type=int, default=200)
    parser.add_argument("--offset", type=int, default=5000)
    parser.add_argument(
        "--out",
        default="artifacts/confirmatory/fiqa_locked_analysis/drift_mechanism.json",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.n_passages <= 0 or args.offset < 3000:
        raise ValueError("use positive samples and an offset beyond all training anchors")

    texts = {}
    for language in sorted(TARGET_LANGS):
        rows = itertools.islice(
            load_miracl_corpus(
                language, limit=args.offset + args.n_passages,
            ),
            args.offset,
            args.offset + args.n_passages,
        )
        texts[language] = [text for _, text in rows if text]
        if len(texts[language]) != args.n_passages:
            raise ValueError(f"{language}: incomplete held-out drift pool")

    model = DenseRetriever(BACKBONE).to(args.device).eval()
    base_doc = {
        language: _encode_all(model, values, False, args.device)
        for language, values in texts.items()
    }
    base_query = {
        language: _encode_all(model, values, True, args.device)
        for language, values in texts.items()
    }
    base_target = {
        row["lang"]: float(row["nDCG@10"])
        for row in load(SOURCE / "pretrained_targets/miracl11.json")
        if row["lang"] in TARGET_LANGS
    }

    # Drift is completed before target outcomes are joined below.
    drift_rows = []
    for tag in TAGS:
        for seed in SEEDS:
            checkpoint = checkpoint_from_source_result(tag, seed)
            strict_load(model, checkpoint)
            model.eval()
            for language in sorted(TARGET_LANGS):
                current_doc = _encode_all(
                    model, texts[language], False, args.device,
                )
                current_query = _encode_all(
                    model, texts[language], True, args.device,
                )
                doc_cos = torch.nn.functional.cosine_similarity(
                    current_doc, base_doc[language], dim=-1,
                )
                query_cos = torch.nn.functional.cosine_similarity(
                    current_query, base_query[language], dim=-1,
                )
                drift_rows.append({
                    "method": tag,
                    "seed": seed,
                    "language": language,
                    "checkpoint": checkpoint,
                    "n_unlabeled_passages": args.n_passages,
                    "document_drift": float(1 - doc_cos.mean()),
                    "document_drift_p90": float(1 - doc_cos.quantile(0.10)),
                    "query_drift": float(1 - query_cos.mean()),
                    "query_drift_p90": float(1 - query_cos.quantile(0.10)),
                })

    targets = {}
    for tag in TAGS:
        for seed in SEEDS:
            for row in load(target_path("miracl", tag, seed)):
                if row["lang"] in TARGET_LANGS:
                    targets[(tag, seed, row["lang"])] = float(row["nDCG@10"])
    for row in drift_rows:
        current = targets[(row["method"], row["seed"], row["language"])]
        row["miracl_ndcg10"] = current
        row["miracl_damage"] = base_target[row["language"]] - current

    aggregate = []
    for tag in TAGS:
        for language in sorted(TARGET_LANGS):
            group = [
                row for row in drift_rows
                if row["method"] == tag and row["language"] == language
            ]
            aggregate.append({
                "method": tag,
                "language": language,
                **{
                    key: float(np.mean([row[key] for row in group]))
                    for key in (
                        "document_drift", "document_drift_p90",
                        "query_drift", "query_drift_p90", "miracl_damage",
                    )
                },
            })

    centered = []
    metrics = (
        "document_drift", "document_drift_p90",
        "query_drift", "query_drift_p90", "miracl_damage",
    )
    for language in sorted(TARGET_LANGS):
        group = [row for row in aggregate if row["language"] == language]
        means = {key: float(np.mean([row[key] for row in group])) for key in metrics}
        for row in group:
            centered.append({
                "method": row["method"], "language": language,
                **{key: row[key] - means[key] for key in metrics},
            })

    correlations = {}
    for metric in metrics[:-1]:
        x = [row[metric] for row in centered]
        y = [row["miracl_damage"] for row in centered]
        correlations[metric] = {
            "pearson_language_centered": correlation(x, y),
            "spearman_language_centered": correlation(x, y, rank=True),
            "leave_one_method_out_pearson": {
                heldout: correlation(
                    [row[metric] for row in centered if row["method"] != heldout],
                    [row["miracl_damage"] for row in centered if row["method"] != heldout],
                )
                for heldout in TAGS
            },
        }

    result = {
        "authority": "docs/WSDM_EXTENSION_PROTOCOL.md",
        "monitor_uses_qrels": False,
        "target_joined_after_monitor_computation": True,
        "pool": {
            "dataset": "miracl/miracl-corpus",
            "languages": sorted(TARGET_LANGS),
            "offset": args.offset,
            "n_passages_per_language": args.n_passages,
            "training_anchor_max_source_offset": 3000,
            "overlap_by_construction": False,
        },
        "rows": drift_rows,
        "seed_aggregated_rows": aggregate,
        "correlations": correlations,
        "warning": (
            "Associational mechanism analysis; report only within-backbone, "
            "language-centered correlations and leave-one-method-out sensitivity."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".json.tmp")
    with temporary.open("w") as handle:
        json.dump(result, handle, indent=2)
    os.replace(temporary, out)
    print(json.dumps(correlations, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
