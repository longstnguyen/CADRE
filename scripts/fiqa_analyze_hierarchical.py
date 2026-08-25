"""Hierarchical seed/query inference for the frozen FiQA panel.

This supplements, rather than overwrites, the locked query-only analysis.
Training seeds are resampled first; source queries are then resampled, while
target queries are resampled within language before macro-aggregation.
"""

from __future__ import annotations

import json
import os
import statistics

import numpy as np

from fiqa_analyze_locked_panel import (
    MRTYDI_LANGS,
    OUT,
    SEEDS,
    SOURCE,
    TARGET_LANGS,
    load,
    source_path,
    target_path,
)

TAGS = ("np", "mrtgt", "wise", "l2sp1", "lora64", "freeze10", "mkd1", "lancer1")
N_BOOT = 20_000


def seed_weights(rng: np.random.Generator, n: int, n_seeds: int) -> np.ndarray:
    choices = rng.integers(0, n_seeds, size=(n, n_seeds))
    return np.stack([(choices == i).mean(axis=1) for i in range(n_seeds)], axis=1)


def hierarchical_source(delta: np.ndarray, seed: int) -> list[float]:
    """delta has shape [training_seed, query]."""
    if delta.ndim != 2 or min(delta.shape) == 0:
        raise ValueError("source delta must be a non-empty seed x query matrix")
    rng = np.random.default_rng(seed)
    samples = np.empty(N_BOOT, dtype=np.float64)
    chunk = 500
    for start in range(0, N_BOOT, chunk):
        size = min(chunk, N_BOOT - start)
        weights = seed_weights(rng, size, delta.shape[0])
        seed_averaged = weights @ delta
        query_indices = rng.integers(0, delta.shape[1], size=(size, delta.shape[1]))
        samples[start:start + size] = np.take_along_axis(
            seed_averaged, query_indices, axis=1,
        ).mean(axis=1)
    return [float(x) for x in np.quantile(samples, (0.025, 0.975))]


def hierarchical_target(
    deltas: dict[str, np.ndarray], seed: int,
) -> list[float]:
    """Each value has shape [training_seed, queries_in_language]."""
    if not deltas:
        raise ValueError("empty target delta")
    shapes = {values.shape[0] for values in deltas.values()}
    if len(shapes) != 1 or any(values.ndim != 2 or values.shape[1] == 0 for values in deltas.values()):
        raise ValueError("target deltas must share a non-empty seed axis")
    n_seeds = next(iter(shapes))
    rng = np.random.default_rng(seed)
    samples = np.empty(N_BOOT, dtype=np.float64)
    chunk = 250
    for start in range(0, N_BOOT, chunk):
        size = min(chunk, N_BOOT - start)
        weights = seed_weights(rng, size, n_seeds)
        language_means = []
        for values in deltas.values():
            seed_averaged = weights @ values
            query_indices = rng.integers(
                0, values.shape[1], size=(size, values.shape[1]),
            )
            language_means.append(
                np.take_along_axis(seed_averaged, query_indices, axis=1).mean(axis=1)
            )
        samples[start:start + size] = np.stack(language_means, axis=1).mean(axis=1)
    return [float(x) for x in np.quantile(samples, (0.025, 0.975))]


def source_seed_query(tag: str, baseline: dict[str, float]) -> np.ndarray:
    qids = sorted(baseline)
    rows = []
    for seed in SEEDS:
        result = load(source_path(tag, seed))["per_query"]
        if sorted(result) != qids:
            raise ValueError(f"source qids differ for {tag}/seed{seed}")
        rows.append([float(result[qid]) - float(baseline[qid]) for qid in qids])
    return np.asarray(rows, dtype=np.float64)


def source_pair_seed_query(left: str, right: str) -> np.ndarray:
    rows = []
    for seed in SEEDS:
        left_result = load(source_path(left, seed))["per_query"]
        right_result = load(source_path(right, seed))["per_query"]
        qids = sorted(left_result)
        if sorted(right_result) != qids:
            raise ValueError(f"source pair qids differ: {left}/{right}/seed{seed}")
        rows.append([
            float(left_result[qid]) - float(right_result[qid]) for qid in qids
        ])
    return np.asarray(rows, dtype=np.float64)


def row_seed_query(
    bench: str, tag: str, baseline_rows: list[dict], languages: set[str],
    per_query_key: str,
) -> dict[str, np.ndarray]:
    baseline = {row["lang"]: row for row in baseline_rows if row["lang"] in languages}
    loaded = [
        {row["lang"]: row for row in load(target_path(bench, tag, seed))}
        for seed in SEEDS
    ]
    out = {}
    for language in sorted(languages):
        base_query = baseline[language][per_query_key]
        qids = sorted(base_query)
        values = []
        for seed_rows in loaded:
            current = seed_rows[language][per_query_key]
            if sorted(current) != qids:
                raise ValueError(f"target qids differ: {bench}/{tag}/{language}")
            values.append([
                float(current[qid]) - float(base_query[qid]) for qid in qids
            ])
        out[language] = np.asarray(values, dtype=np.float64)
    return out


def row_pair_seed_query(
    bench: str, left: str, right: str, languages: set[str], per_query_key: str,
) -> dict[str, np.ndarray]:
    left_loaded = [
        {row["lang"]: row for row in load(target_path(bench, left, seed))}
        for seed in SEEDS
    ]
    right_loaded = [
        {row["lang"]: row for row in load(target_path(bench, right, seed))}
        for seed in SEEDS
    ]
    out = {}
    for language in sorted(languages):
        qids = sorted(left_loaded[0][language][per_query_key])
        values = []
        for left_rows, right_rows in zip(left_loaded, right_loaded, strict=True):
            left_query = left_rows[language][per_query_key]
            right_query = right_rows[language][per_query_key]
            if sorted(left_query) != qids or sorted(right_query) != qids:
                raise ValueError(f"paired qids differ: {bench}/{left}/{right}/{language}")
            values.append([
                float(left_query[qid]) - float(right_query[qid]) for qid in qids
            ])
        out[language] = np.asarray(values, dtype=np.float64)
    return out


def lareqa_seed_query(
    tag: str, baseline: dict, metric: str,
) -> dict[str, np.ndarray]:
    base_query = baseline["per_query"]
    loaded = [load(target_path("lareqa", tag, seed))["per_query"] for seed in SEEDS]
    qids = sorted(base_query)
    if any(sorted(result) != qids for result in loaded):
        raise ValueError(f"LAReQA qids differ for {tag}/{metric}")
    grouped: dict[str, list[list[float]]] = {}
    for qid in qids:
        language = qid.split("::", 1)[0]
        if language not in grouped:
            grouped[language] = [[] for _ in SEEDS]
        for index, result in enumerate(loaded):
            grouped[language][index].append(
                float(result[qid][metric]) - float(base_query[qid][metric])
            )
    return {key: np.asarray(value, dtype=np.float64) for key, value in grouped.items()}


def lareqa_pair_seed_query(
    left: str, right: str, metric: str,
) -> dict[str, np.ndarray]:
    left_loaded = [load(target_path("lareqa", left, seed))["per_query"] for seed in SEEDS]
    right_loaded = [load(target_path("lareqa", right, seed))["per_query"] for seed in SEEDS]
    qids = sorted(left_loaded[0])
    if any(sorted(result) != qids for result in left_loaded + right_loaded):
        raise ValueError(f"LAReQA pair qids differ for {left}/{right}/{metric}")
    grouped: dict[str, list[list[float]]] = {}
    for qid in qids:
        language = qid.split("::", 1)[0]
        if language not in grouped:
            grouped[language] = [[] for _ in SEEDS]
        for index, (left_result, right_result) in enumerate(
            zip(left_loaded, right_loaded, strict=True)
        ):
            grouped[language][index].append(
                float(left_result[qid][metric]) - float(right_result[qid][metric])
            )
    return {key: np.asarray(value, dtype=np.float64) for key, value in grouped.items()}


def estimate(values: np.ndarray | dict[str, np.ndarray]) -> float:
    if isinstance(values, dict):
        return float(statistics.mean(float(array.mean()) for array in values.values()))
    return float(values.mean())


def main() -> None:
    base_source = load(SOURCE / "test_baseline.json")["per_query"]
    base_miracl = load(SOURCE / "pretrained_targets/miracl11.json")
    base_lareqa = load(SOURCE / "pretrained_targets/lareqa11.json")
    base_mrtydi = load(SOURCE / "pretrained_targets/mrtydi10.json")
    report: dict[str, object] = {
        "authority": "docs/WSDM_EXTENSION_PROTOCOL.md",
        "selection_changed": False,
        "resampling": (
            "training seeds first; paired source queries or target queries "
            "within language second; target languages macro-averaged"
        ),
        "bootstrap_samples": N_BOOT,
        "methods_vs_pretrained": {},
        "mrtgt_minus_comparator": {},
    }
    for index, tag in enumerate(TAGS):
        source = source_seed_query(tag, base_source)
        miracl = row_seed_query(
            "miracl", tag, base_miracl, TARGET_LANGS, "per_query",
        )
        la_all = lareqa_seed_query(tag, base_lareqa, "mAP_all")
        la_cross = lareqa_seed_query(tag, base_lareqa, "mAP_cross")
        mrtydi = row_seed_query(
            "mrtydi", tag, base_mrtydi, MRTYDI_LANGS, "per_query",
        )
        mrtydi_mrr = row_seed_query(
            "mrtydi", tag, base_mrtydi, MRTYDI_LANGS, "per_query_MRR@100",
        )
        report["methods_vs_pretrained"][tag] = {
            "source_ndcg10": {
                "estimate": estimate(source),
                "hierarchical_ci95": hierarchical_source(source, 10_000 + index),
            },
            "miracl4_ndcg10": {
                "estimate": estimate(miracl),
                "hierarchical_ci95": hierarchical_target(miracl, 20_000 + index),
            },
            "lareqa_map_all": {
                "estimate": estimate(la_all),
                "hierarchical_ci95": hierarchical_target(la_all, 30_000 + index),
            },
            "lareqa_map_cross": {
                "estimate": estimate(la_cross),
                "hierarchical_ci95": hierarchical_target(la_cross, 40_000 + index),
            },
            "mrtydi3_ndcg10": {
                "estimate": estimate(mrtydi),
                "hierarchical_ci95": hierarchical_target(mrtydi, 50_000 + index),
            },
            "mrtydi3_mrr100": {
                "estimate": estimate(mrtydi_mrr),
                "hierarchical_ci95": hierarchical_target(mrtydi_mrr, 55_000 + index),
            },
        }

    for index, comparator in enumerate(tag for tag in TAGS if tag != "mrtgt"):
        source = source_pair_seed_query("mrtgt", comparator)
        miracl = row_pair_seed_query(
            "miracl", "mrtgt", comparator, TARGET_LANGS, "per_query",
        )
        la_all = lareqa_pair_seed_query("mrtgt", comparator, "mAP_all")
        la_cross = lareqa_pair_seed_query("mrtgt", comparator, "mAP_cross")
        mrtydi = row_pair_seed_query(
            "mrtydi", "mrtgt", comparator, MRTYDI_LANGS, "per_query",
        )
        mrtydi_mrr = row_pair_seed_query(
            "mrtydi", "mrtgt", comparator, MRTYDI_LANGS,
            "per_query_MRR@100",
        )
        report["mrtgt_minus_comparator"][comparator] = {
            "source_ndcg10": {
                "estimate": estimate(source),
                "hierarchical_ci95": hierarchical_source(source, 60_000 + index),
            },
            "miracl4_ndcg10": {
                "estimate": estimate(miracl),
                "hierarchical_ci95": hierarchical_target(miracl, 70_000 + index),
            },
            "lareqa_map_all": {
                "estimate": estimate(la_all),
                "hierarchical_ci95": hierarchical_target(la_all, 80_000 + index),
            },
            "lareqa_map_cross": {
                "estimate": estimate(la_cross),
                "hierarchical_ci95": hierarchical_target(la_cross, 90_000 + index),
            },
            "mrtydi3_ndcg10": {
                "estimate": estimate(mrtydi),
                "hierarchical_ci95": hierarchical_target(mrtydi, 100_000 + index),
            },
            "mrtydi3_mrr100": {
                "estimate": estimate(mrtydi_mrr),
                "hierarchical_ci95": hierarchical_target(mrtydi_mrr, 105_000 + index),
            },
        }

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "locked_panel_hierarchical.json"
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w") as handle:
        json.dump(report, handle, indent=2)
    os.replace(temporary, path)

    metrics = (
        "source_ndcg10", "miracl4_ndcg10", "lareqa_map_all",
        "lareqa_map_cross", "mrtydi3_ndcg10", "mrtydi3_mrr100",
    )
    lines = [
        "# Locked FiQA panel: hierarchical inference", "",
        "Each CI resamples training seeds before paired queries; multilingual",
        "queries are resampled within language and languages are macro-averaged.", "",
        "| method | FiQA | MIRACL-4 | LAReQA-all | LAReQA-cross | MrTyDi nDCG@10 | MrTyDi MRR@100 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in TAGS:
        row = report["methods_vs_pretrained"][tag]
        cells = []
        for metric in metrics:
            item = row[metric]
            lo, hi = item["hierarchical_ci95"]
            cells.append(f"{item['estimate']:+.4f} [{lo:+.4f},{hi:+.4f}]")
        lines.append("| " + tag + " | " + " | ".join(cells) + " |")
    md_path = OUT / "locked_panel_hierarchical.md"
    temporary = md_path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n")
    os.replace(temporary, md_path)
    print(f"saved -> {path}")
    print(f"saved -> {md_path}")


if __name__ == "__main__":
    main()
