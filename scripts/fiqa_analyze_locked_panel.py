"""Aggregate the PAPER_LOCK FiQA panel without target-guided selection."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import numpy as np

SOURCE = Path("artifacts/confirmatory/fiqa_source")
RELATED = Path("artifacts/confirmatory/fiqa_related")
PERQUERY = Path("artifacts/confirmatory/fiqa_perquery")
OUT = Path("artifacts/confirmatory/fiqa_locked_analysis")
SEEDS = (0, 1, 2)
TARGET_LANGS = {"sw", "te", "bn", "yo"}
MRTYDI_LANGS = {"sw", "te", "bn"}


def load(path: Path):
    with path.open() as handle:
        return json.load(handle)


def source_path(tag: str, seed: int) -> Path:
    if tag == "np":
        return (SOURCE / "test_np_selected.json" if seed == 0 else
                SOURCE / f"test_np_lr1e6_s{seed}_epoch1.json")
    if tag == "mrtgt":
        return (SOURCE / "test_mrtgt_selected.json" if seed == 0 else
                SOURCE / f"test_mrtgt_lr1e6_s{seed}_epoch1.json")
    return RELATED / f"test_{tag}_s{seed}.json"


def target_path(bench: str, tag: str, seed: int) -> Path:
    if bench in {"miracl", "mrtydi"}:
        return PERQUERY / f"target_{bench}_{tag}_s{seed}.json"
    if tag in {"np", "mrtgt"}:
        return PERQUERY / f"target_lareqa_{tag}_s{seed}.json"
    return RELATED / f"target_{bench}_{tag}_s{seed}.json"


def bootstrap_mean(delta: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = np.empty(20_000, dtype=np.float64)
    for start in range(0, len(samples), 1_000):
        indices = rng.integers(0, len(delta), size=(1_000, len(delta)))
        samples[start:start + 1_000] = delta[indices].mean(axis=1)
    return [float(x) for x in np.quantile(samples, (0.025, 0.975))]


def bootstrap_stratified(
    deltas: dict[str, np.ndarray], seed: int,
) -> list[float]:
    """Resample queries inside each language, then macro-average languages."""
    if not deltas or any(len(values) == 0 for values in deltas.values()):
        raise ValueError("empty stratified bootstrap group")
    rng = np.random.default_rng(seed)
    samples = np.empty(20_000, dtype=np.float64)
    chunk = 500
    for start in range(0, len(samples), chunk):
        group_means = []
        for values in deltas.values():
            indices = rng.integers(0, len(values), size=(chunk, len(values)))
            group_means.append(values[indices].mean(axis=1))
        samples[start:start + chunk] = np.stack(group_means).mean(axis=0)
    return [float(value) for value in np.quantile(samples, (0.025, 0.975))]


def row_deltas(
    baseline_rows: list[dict], seed_rows: list[list[dict]],
    languages: set[str], per_query_key: str,
) -> dict[str, np.ndarray]:
    base = {row["lang"]: row for row in baseline_rows if row["lang"] in languages}
    seeds = [
        {row["lang"]: row for row in rows if row["lang"] in languages}
        for rows in seed_rows
    ]
    result = {}
    for language in sorted(languages):
        base_query = base[language][per_query_key]
        qids = sorted(base_query)
        for seed in seeds:
            if sorted(seed[language][per_query_key]) != qids:
                raise ValueError(f"target query mismatch: {language}/{per_query_key}")
        result[language] = np.asarray([
            statistics.mean(float(seed[language][per_query_key][qid]) for seed in seeds)
            - float(base_query[qid]) for qid in qids
        ])
    return result


def lareqa_deltas(
    baseline: dict, seeds: list[dict], metric: str,
) -> dict[str, np.ndarray]:
    base_query = baseline["per_query"]
    qids = sorted(base_query)
    for seed in seeds:
        if sorted(seed["per_query"]) != qids:
            raise ValueError(f"LAReQA query mismatch for {metric}")
    grouped: dict[str, list[float]] = {}
    for qid in qids:
        language = qid.split("::", 1)[0]
        grouped.setdefault(language, []).append(
            statistics.mean(float(seed["per_query"][qid][metric]) for seed in seeds)
            - float(base_query[qid][metric])
        )
    return {key: np.asarray(value) for key, value in grouped.items()}


def paired_row_deltas(
    left_seeds: list[list[dict]], right_seeds: list[list[dict]],
    languages: set[str], per_query_key: str,
) -> dict[str, np.ndarray]:
    left = [{row["lang"]: row for row in rows} for rows in left_seeds]
    right = [{row["lang"]: row for row in rows} for rows in right_seeds]
    result = {}
    for language in sorted(languages):
        qids = sorted(left[0][language][per_query_key])
        for seed in left + right:
            if sorted(seed[language][per_query_key]) != qids:
                raise ValueError(f"pairwise query mismatch: {language}/{per_query_key}")
        result[language] = np.asarray([
            statistics.mean(float(seed[language][per_query_key][qid]) for seed in left)
            - statistics.mean(float(seed[language][per_query_key][qid]) for seed in right)
            for qid in qids
        ])
    return result


def paired_lareqa_deltas(
    left: list[dict], right: list[dict], metric: str,
) -> dict[str, np.ndarray]:
    qids = sorted(left[0]["per_query"])
    for seed in left + right:
        if sorted(seed["per_query"]) != qids:
            raise ValueError(f"pairwise LAReQA mismatch: {metric}")
    grouped: dict[str, list[float]] = {}
    for qid in qids:
        language = qid.split("::", 1)[0]
        grouped.setdefault(language, []).append(
            statistics.mean(float(seed["per_query"][qid][metric]) for seed in left)
            - statistics.mean(float(seed["per_query"][qid][metric]) for seed in right)
        )
    return {key: np.asarray(value) for key, value in grouped.items()}


def mean_sd(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": float(statistics.mean(values)),
        "sd": float(statistics.stdev(values)) if len(values) > 1 else None,
        "values": values,
    }


def macro_rows(rows: list[dict], metric: str, languages: set[str]) -> float:
    selected = [float(row[metric]) for row in rows if row["lang"] in languages]
    if len(selected) != len(languages):
        raise ValueError(f"missing languages for {metric}: {languages}")
    return float(statistics.mean(selected))


def per_query_complete(rows: list[dict], languages: set[str]) -> bool:
    chosen = [row for row in rows if row["lang"] in languages]
    return len(chosen) == len(languages) and all(
        len(row.get("per_query", {})) == row["n_queries"] for row in chosen
    )


def main() -> None:
    base_source = load(SOURCE / "test_baseline.json")
    base_query = base_source["per_query"]
    base_miracl_rows = load(SOURCE / "pretrained_targets/miracl11.json")
    base_lareqa = load(SOURCE / "pretrained_targets/lareqa11.json")
    base_mrtydi_rows = load(SOURCE / "pretrained_targets/mrtydi10.json")
    baseline = {
        "source_ndcg10": base_source["metrics"]["nDCG@10"],
        "miracl4_ndcg10": macro_rows(base_miracl_rows, "nDCG@10", TARGET_LANGS),
        "lareqa_map_all": base_lareqa["macro_metrics"]["mAP_all"],
        "lareqa_map_cross": base_lareqa["macro_metrics"]["mAP_cross"],
        "mrtydi3_ndcg10": macro_rows(base_mrtydi_rows, "nDCG@10", MRTYDI_LANGS),
        "mrtydi3_mrr100": macro_rows(base_mrtydi_rows, "MRR@100", MRTYDI_LANGS),
    }
    tags = ("np", "mrtgt", "wise", "l2sp1", "lora64", "freeze10", "mkd1", "lancer1")
    report: dict[str, object] = {
        "authority": "docs/PAPER_LOCK.md",
        "selection": "source validation only; targets never select a row",
        "baseline": baseline,
        "methods": {},
        "pairwise_mrtgt_minus": {},
    }
    for method_index, tag in enumerate(tags):
        sources = [load(source_path(tag, seed)) for seed in SEEDS]
        qids = sorted(base_query)
        seed_query = []
        for result in sources:
            if sorted(result["per_query"]) != qids:
                raise ValueError(f"source query mismatch: {tag}")
            seed_query.append(result["per_query"])
        delta = np.asarray([
            statistics.mean(float(result[qid]) for result in seed_query)
            - float(base_query[qid]) for qid in qids
        ])
        source_values = [float(row["metrics"]["nDCG@10"]) for row in sources]
        source_ci = bootstrap_mean(delta, 100 + method_index)
        row: dict[str, object] = {
            "source_ndcg10": mean_sd(source_values),
            "source_delta_vs_pretrained": float(statistics.mean(source_values) - baseline["source_ndcg10"]),
            "source_paired_ci95": source_ci,
            "source_ci_strictly_positive": source_ci[0] > 0,
            "targets": {},
        }
        available_seeds = list(SEEDS)
        miracl, la_all, la_cross, tydi_n, tydi_m = [], [], [], [], []
        miracl_rows, lareqa_rows, mrtydi_rows = [], [], []
        miracl_per_query, mrtydi_per_query = True, True
        for seed in available_seeds:
            mir = load(target_path("miracl", tag, seed))
            lar = load(target_path("lareqa", tag, seed))
            tyd = load(target_path("mrtydi", tag, seed))
            miracl_rows.append(mir)
            lareqa_rows.append(lar)
            mrtydi_rows.append(tyd)
            miracl.append(macro_rows(mir, "nDCG@10", TARGET_LANGS))
            la_all.append(float(lar["macro_metrics"]["mAP_all"]))
            la_cross.append(float(lar["macro_metrics"]["mAP_cross"]))
            tydi_n.append(macro_rows(tyd, "nDCG@10", MRTYDI_LANGS))
            tydi_m.append(macro_rows(tyd, "MRR@100", MRTYDI_LANGS))
            miracl_per_query &= per_query_complete(mir, TARGET_LANGS)
            mrtydi_per_query &= per_query_complete(tyd, MRTYDI_LANGS)
        miracl_ci = bootstrap_stratified(
            row_deltas(base_miracl_rows, miracl_rows, TARGET_LANGS, "per_query"),
            1_000 + method_index,
        )
        la_all_ci = bootstrap_stratified(
            lareqa_deltas(base_lareqa, lareqa_rows, "mAP_all"),
            2_000 + method_index,
        )
        la_cross_ci = bootstrap_stratified(
            lareqa_deltas(base_lareqa, lareqa_rows, "mAP_cross"),
            3_000 + method_index,
        )
        mrtydi_ci = bootstrap_stratified(
            row_deltas(base_mrtydi_rows, mrtydi_rows, MRTYDI_LANGS, "per_query"),
            4_000 + method_index,
        )
        row["targets"] = {
            "evaluated_seeds": available_seeds,
            "miracl4_ndcg10": mean_sd(miracl),
            "miracl4_delta": float(statistics.mean(miracl) - baseline["miracl4_ndcg10"]),
            "miracl4_delta_ci95": miracl_ci,
            "lareqa_map_all": mean_sd(la_all),
            "lareqa_map_all_delta": float(statistics.mean(la_all) - baseline["lareqa_map_all"]),
            "lareqa_map_all_delta_ci95": la_all_ci,
            "lareqa_map_cross": mean_sd(la_cross),
            "lareqa_map_cross_delta": float(statistics.mean(la_cross) - baseline["lareqa_map_cross"]),
            "lareqa_map_cross_delta_ci95": la_cross_ci,
            "mrtydi3_ndcg10": mean_sd(tydi_n),
            "mrtydi3_ndcg10_delta": float(statistics.mean(tydi_n) - baseline["mrtydi3_ndcg10"]),
            "mrtydi3_ndcg10_delta_ci95": mrtydi_ci,
            "mrtydi3_mrr100": mean_sd(tydi_m),
            "miracl_per_query_complete": miracl_per_query,
            "mrtydi_per_query_complete": mrtydi_per_query,
        }
        report["methods"][tag] = row

    # The proposed method must be compared directly, not only through separate
    # intervals against pretrained. All pairings use the same frozen seeds and
    # common queries; no result selects a comparator.
    def loaded_target_seeds(bench: str, tag: str):
        return [load(target_path(bench, tag, seed)) for seed in SEEDS]

    mrtgt_source = [load(source_path("mrtgt", seed)) for seed in SEEDS]
    mrtgt_mir = loaded_target_seeds("miracl", "mrtgt")
    mrtgt_la = loaded_target_seeds("lareqa", "mrtgt")
    mrtgt_tydi = loaded_target_seeds("mrtydi", "mrtgt")
    for comparator_index, comparator in enumerate(tag for tag in tags if tag != "mrtgt"):
        comparator_source = [load(source_path(comparator, seed)) for seed in SEEDS]
        qids = sorted(mrtgt_source[0]["per_query"])
        source_delta = np.asarray([
            statistics.mean(float(seed["per_query"][qid]) for seed in mrtgt_source)
            - statistics.mean(float(seed["per_query"][qid]) for seed in comparator_source)
            for qid in qids
        ])
        comp_mir = loaded_target_seeds("miracl", comparator)
        comp_la = loaded_target_seeds("lareqa", comparator)
        comp_tydi = loaded_target_seeds("mrtydi", comparator)
        report["pairwise_mrtgt_minus"][comparator] = {
            "source_ndcg10": {
                "estimate": float(source_delta.mean()),
                "ci95": bootstrap_mean(source_delta, 5_000 + comparator_index),
            },
            "miracl4_ndcg10": {
                "estimate": float(
                    report["methods"]["mrtgt"]["targets"]["miracl4_ndcg10"]["mean"]
                    - report["methods"][comparator]["targets"]["miracl4_ndcg10"]["mean"]
                ),
                "ci95": bootstrap_stratified(
                    paired_row_deltas(mrtgt_mir, comp_mir, TARGET_LANGS, "per_query"),
                    6_000 + comparator_index,
                ),
            },
            "lareqa_map_all": {
                "estimate": float(
                    report["methods"]["mrtgt"]["targets"]["lareqa_map_all"]["mean"]
                    - report["methods"][comparator]["targets"]["lareqa_map_all"]["mean"]
                ),
                "ci95": bootstrap_stratified(
                    paired_lareqa_deltas(mrtgt_la, comp_la, "mAP_all"),
                    7_000 + comparator_index,
                ),
            },
            "lareqa_map_cross": {
                "estimate": float(
                    report["methods"]["mrtgt"]["targets"]["lareqa_map_cross"]["mean"]
                    - report["methods"][comparator]["targets"]["lareqa_map_cross"]["mean"]
                ),
                "ci95": bootstrap_stratified(
                    paired_lareqa_deltas(mrtgt_la, comp_la, "mAP_cross"),
                    8_000 + comparator_index,
                ),
            },
            "mrtydi3_ndcg10": {
                "estimate": float(
                    report["methods"]["mrtgt"]["targets"]["mrtydi3_ndcg10"]["mean"]
                    - report["methods"][comparator]["targets"]["mrtydi3_ndcg10"]["mean"]
                ),
                "ci95": bootstrap_stratified(
                    paired_row_deltas(mrtgt_tydi, comp_tydi, MRTYDI_LANGS, "per_query"),
                    9_000 + comparator_index,
                ),
            },
        }

    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT / "locked_panel_summary.json"
    temporary = json_path.with_suffix(".json.tmp")
    with temporary.open("w") as handle:
        json.dump(report, handle, indent=2)
    os.replace(temporary, json_path)

    lines = [
        "# Locked FiQA panel", "",
        "Selection is source-only. CIs pair common queries after averaging the",
        "three frozen seeds; target CIs resample queries within language before",
        "macro-averaging languages.", "",
        "| method | FiQA delta (95% CI) | MIRACL-4 delta (95% CI) | LAReQA-all delta (95% CI) | LAReQA-cross delta (95% CI) | MrTyDi-3 delta (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag in tags:
        row = report["methods"][tag]
        targets = row["targets"]
        ci = row["source_paired_ci95"]
        mir_ci = targets["miracl4_delta_ci95"]
        la_all_ci = targets["lareqa_map_all_delta_ci95"]
        la_cross_ci = targets["lareqa_map_cross_delta_ci95"]
        tydi_ci = targets["mrtydi3_ndcg10_delta_ci95"]
        lines.append(
            f"| {tag} | {row['source_delta_vs_pretrained']:+.4f} "
            f"[{ci[0]:+.4f},{ci[1]:+.4f}] | "
            f"{targets['miracl4_delta']:+.4f} [{mir_ci[0]:+.4f},{mir_ci[1]:+.4f}] | "
            f"{targets['lareqa_map_all_delta']:+.4f} [{la_all_ci[0]:+.4f},{la_all_ci[1]:+.4f}] | "
            f"{targets['lareqa_map_cross_delta']:+.4f} [{la_cross_ci[0]:+.4f},{la_cross_ci[1]:+.4f}] | "
            f"{targets['mrtydi3_ndcg10_delta']:+.4f} [{tydi_ci[0]:+.4f},{tydi_ci[1]:+.4f}] |"
        )
    markdown_path = OUT / "locked_panel_summary.md"
    temporary = markdown_path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n")
    os.replace(temporary, markdown_path)
    print(f"saved {json_path} and {markdown_path}")


if __name__ == "__main__":
    main()
