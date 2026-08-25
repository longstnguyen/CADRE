"""Evaluate real cross-language retrieval on LAReQA/XQuAD-R.

MIRACL and Mr.TyDi are monolingual retrieval tasks evaluated separately in
each language. LAReQA instead places answers from eleven languages in one pool,
so a query must rank relevant answers above same-language distractors. We report
the official all-pool mAP plus cross-only and mono-only decompositions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cadre import DenseRetriever
from cadre.eval import _encode_all
from cadre.provenance import checkpoint_identity

LANGS = ("ar", "de", "el", "en", "es", "hi", "ru", "th", "tr", "vi", "zh")
OFFICIAL_QUESTIONS_PER_LANG = 1190
OFFICIAL_CANDIDATES_PER_LANG = {
    "ar": 1222, "de": 1276, "el": 1234, "en": 1180, "es": 1215,
    "hi": 1244, "ru": 1219, "th": 852, "tr": 1167, "vi": 1209,
    "zh": 1196,
}
LAREQA_REVISION = "9bc8c7fb6dd8d01d72a05a93c2cb96882b0d299c"
OFFICIAL_FILE_SHA256 = {
    "ar": "c52922d3b8ac1ae03ed5ac38647ad59870dca3dda2beefe18ecdc30729acb69d",
    "de": "16fb0f4bf4916154b585a20c24c66074591c9718a1affe764ff4697572328949",
    "el": "163fd43ee785a30eb534ae2061e9eaa766a7ee4e8ffce5e4b422480c150f64b6",
    "en": "7b0954f39297c27a31fef610f0883337dd2907fa8699151dc922afdd0fa12ffe",
    "es": "f8e836b2d91009c4363e04315f7ede363eedbbb49c67dda60de6c4aa782f58de",
    "hi": "ea45ba8ae4513d1533b222bebdc02a90bc319c055d3aeea68584a053d2e92872",
    "ru": "7f4dff853538b9a5fcc28c070b8bb983a5c5d190ac747b8e005a1ada9cab18f1",
    "th": "c3a041864c3a9fb0b4dd91cfdf99cf36b411b3e704c58a303c97bc6dc786cfe4",
    "tr": "f3e8c13002bbce154a4578f535f7533cb70f3da08840e6b62735935baec7bd94",
    "vi": "e35926bf5cc6fc6ecbdfca49467aabeb454f08d152d7818143a906bd31dde995",
    "zh": "80c2cde7b9c2fb134c303cbb52f2ba396ead9eb0014aec43993543d2ba9e93ed",
}
BASE_URL = (
    "https://raw.githubusercontent.com/google-research-datasets/"
    f"lareqa/{LAREQA_REVISION}/xquad-r"
)


def ensure_data(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        out = cache / f"{lang}.json"
        if (
            out.exists()
            and hashlib.sha256(out.read_bytes()).hexdigest()
            == OFFICIAL_FILE_SHA256[lang]
        ):
            continue
        tmp = out.with_suffix(".json.tmp")
        print(f"download LAReQA {lang}", flush=True)
        urllib.request.urlretrieve(f"{BASE_URL}/{lang}.json", tmp)
        got = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if got != OFFICIAL_FILE_SHA256[lang]:
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"LAReQA {lang} checksum mismatch: {got}"
            )
        os.replace(tmp, out)


def answer_sentence(paragraph: dict, qa: dict) -> int:
    starts = [a["answer_start"] for a in qa["answers"]]
    hits = {
        i for i, (lo, hi) in enumerate(paragraph["sentence_breaks"])
        if any(lo <= s < hi for s in starts)
    }
    if not hits:
        # Some sentence spans leave the separating whitespace uncovered.
        hits = {
            i for i, (lo, hi) in enumerate(paragraph["sentence_breaks"])
            if any(lo <= s <= hi for s in starts)
        }
    if len(hits) != 1:
        raise ValueError(f"cannot resolve answer sentence for {qa['id']}: {hits}")
    return next(iter(hits))


def build_data(cache: Path):
    candidates: list[str] = []
    cand_langs: list[str] = []
    positives: dict[str, list[int]] = defaultdict(list)
    queries: list[tuple[str, str, str]] = []

    for lang in LANGS:
        obj = json.load((cache / f"{lang}.json").open())
        for article in obj["data"]:
            for paragraph in article["paragraphs"]:
                local_docs = []
                for sentence in paragraph["sentences"]:
                    local_docs.append(len(candidates))
                    candidates.append(sentence)
                    cand_langs.append(lang)
                for qa in paragraph["qas"]:
                    si = answer_sentence(paragraph, qa)
                    positives[qa["id"]].append(local_docs[si])
                    queries.append((f"{lang}::{qa['id']}", lang, qa["question"]))

    expected = set(LANGS)
    for qid, pos in positives.items():
        got = {cand_langs[i] for i in pos}
        if got != expected:
            raise ValueError(f"{qid}: positive languages {sorted(got)}")
    if len({q[0] for q in queries}) != len(queries):
        raise ValueError("duplicate query ids")
    query_counts = {
        lang: sum(qlang == lang for _, qlang, _ in queries) for lang in LANGS
    }
    candidate_counts = {
        lang: sum(clang == lang for clang in cand_langs) for lang in LANGS
    }
    expected_queries = {
        lang: OFFICIAL_QUESTIONS_PER_LANG for lang in LANGS
    }
    if query_counts != expected_queries:
        raise ValueError(
            f"XQuAD-R query counts differ from official release: {query_counts}"
        )
    if candidate_counts != OFFICIAL_CANDIDATES_PER_LANG:
        raise ValueError(
            "XQuAD-R candidate counts differ from official release: "
            f"{candidate_counts}"
        )
    return candidates, cand_langs, positives, queries


def rank_metrics(scores: torch.Tensor, pos_idx: torch.Tensor,
                 allowed: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    if allowed is not None:
        scores = scores.masked_fill(~allowed.unsqueeze(0), -torch.inf)
    pscore = scores.gather(1, pos_idx)
    ranks = 1 + (scores.unsqueeze(1) > pscore.unsqueeze(2)).sum(2)
    ranks = ranks.sort(1).values.float()
    nrel = ranks.size(1)
    rel_order = torch.arange(1, nrel + 1, device=scores.device).float()
    ap = (rel_order.unsqueeze(0) / ranks).mean(1)
    rr = 1.0 / ranks[:, 0]
    recall10 = (ranks <= 10).float().mean(1)
    dcg = torch.where(ranks <= 10, 1.0 / torch.log2(ranks + 1), 0.0).sum(1)
    ideal_ranks = torch.arange(1, min(10, nrel) + 1, device=scores.device).float()
    idcg = (1.0 / torch.log2(ideal_ranks + 1)).sum()
    return {"mAP": ap, "MRR": rr, "Recall@10": recall10,
            "nDCG@10": dcg / idcg}


def macro_language_metrics(by_lang: dict, languages=LANGS) -> dict[str, float]:
    """Macro-average query-language means without query-count weighting."""
    keys = set.intersection(*[
        set(by_lang[lang]) for lang in languages
    ])
    return {
        key: float(np.mean([
            np.mean(by_lang[lang][key]) for lang in languages
        ]))
        for key in keys
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default=None)
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--backbone", default="intfloat/multilingual-e5-base")
    ap.add_argument("--cache", default="artifacts/cache/lareqa")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--validate_data", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache)
    ensure_data(cache)
    candidates, cand_langs, positives, queries = build_data(cache)
    print(f"LAReQA: {len(queries)} queries, {len(candidates)} candidates", flush=True)
    if args.validate_data:
        return
    if not args.checkpoint or not args.out:
        ap.error("checkpoint and out are required unless --validate_data is used")

    dev = args.device
    model = DenseRetriever(args.backbone).to(dev).eval()
    if args.checkpoint != args.backbone:
        sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.validate_checkpoint(sd)
        sd = sd["encoder"] if isinstance(sd, dict) and "encoder" in sd else sd
        model.encoder.load_state_dict(sd)
    artifact = checkpoint_identity(
        args.checkpoint, args.backbone, model.metadata()
    )
    doc_emb = _encode_all(model, candidates, False, dev).to(dev)
    cand_langs_np = np.asarray(cand_langs)

    per_query = {}
    aggregate: dict[str, list[float]] = defaultdict(list)
    by_lang: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list))

    for qlang in LANGS:
        qrows = [q for q in queries if q[1] == qlang]
        q_emb = _encode_all(model, [q[2] for q in qrows], True, dev)
        same = torch.tensor(cand_langs_np == qlang, device=dev)
        for start in range(0, len(qrows), args.batch_size):
            batch = qrows[start:start + args.batch_size]
            qe = q_emb[start:start + len(batch)].to(dev)
            scores = qe @ doc_emb.T
            full_pos = torch.tensor([positives[qid.split("::", 1)[1]]
                                     for qid, _, _ in batch], device=dev)
            cross_pos = torch.tensor([
                [i for i in positives[qid.split("::", 1)[1]]
                 if cand_langs[i] != qlang]
                for qid, _, _ in batch
            ], device=dev)
            mono_pos = torch.tensor([
                [i for i in positives[qid.split("::", 1)[1]]
                 if cand_langs[i] == qlang]
                for qid, _, _ in batch
            ], device=dev)

            modes = {
                "all": rank_metrics(scores, full_pos),
                "cross": rank_metrics(scores, cross_pos, ~same),
                "mono": rank_metrics(scores, mono_pos, same),
            }
            top1_lang = cand_langs_np[scores.argmax(1).cpu().numpy()]
            for i, (qid, _, _) in enumerate(batch):
                row = {}
                for mode, vals in modes.items():
                    for metric, tensor in vals.items():
                        key = f"{metric}_{mode}"
                        value = float(tensor[i])
                        row[key] = value
                        aggregate[key].append(value)
                        by_lang[qlang][key].append(value)
                value = float(top1_lang[i] == qlang)
                row["self_language_top1"] = value
                aggregate["self_language_top1"].append(value)
                by_lang[qlang]["self_language_top1"].append(value)
                per_query[qid] = row
        print(f"  {qlang}: cross mAP="
              f"{np.mean(by_lang[qlang]['mAP_cross']):.4f}", flush=True)

    result = {
        "benchmark": "LAReQA/XQuAD-R",
        "n_queries": len(queries),
        "n_candidates": len(candidates),
        "languages": list(LANGS),
        "data": {
            "repository": "google-research-datasets/lareqa",
            "revision": LAREQA_REVISION,
            "files_sha256": {
                lang: hashlib.sha256(
                    (cache / f"{lang}.json").read_bytes()
                ).hexdigest()
                for lang in LANGS
            },
            "official_questions_per_language":
                OFFICIAL_QUESTIONS_PER_LANG,
            "official_candidates_per_language":
                OFFICIAL_CANDIDATES_PER_LANG,
        },
        "model": model.metadata(),
        "checkpoint": artifact,
        "metrics": {k: float(np.mean(v)) for k, v in aggregate.items()},
        # Keep the official all-query mean above, and separately expose the
        # language-balanced point estimate used by the confirmatory protocol.
        "macro_metrics": macro_language_metrics(by_lang),
        "by_query_lang": {
            lang: {k: float(np.mean(v)) for k, v in vals.items()}
            for lang, vals in by_lang.items()
        },
        "per_query": per_query,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    json.dump(result, tmp.open("w"))
    os.replace(tmp, out)
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
