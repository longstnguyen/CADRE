"""Exact official FiQA source evaluation with per-query scores."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from ir_measures import AP, R, calc_aggregate, iter_calc, nDCG

from cadre import DenseRetriever
from cadre.eval import _encode_all, _exact_topk_blockwise
from cadre.provenance import checkpoint_identity
from fiqa_prepare_source import BACKBONE, SOURCE_SPECS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--source", choices=sorted(SOURCE_SPECS), default="fiqa")
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    source = SOURCE_SPECS[args.source]
    corpus_ds = load_dataset(
        source["corpus"], "corpus", split="corpus",
        revision=source["corpus_revision"],
    )
    query_ds = load_dataset(
        source["corpus"], "queries", split="queries",
        revision=source["corpus_revision"],
    )
    qrel_ds = load_dataset(
        source["qrels"], split=args.split, revision=source["qrels_revision"],
    )
    all_queries = {str(row["_id"]): str(row["text"]) for row in query_ds}
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in qrel_ds:
        if int(row["score"]) > 0:
            qrels[str(row["query-id"])][str(row["corpus-id"])] = int(row["score"])
    qids = sorted(qrels, key=(int if args.source == "fiqa" else str))
    docids = [str(row["_id"]) for row in corpus_ds]
    doctexts = [
        (f"{str(row.get('title') or '').strip()} {str(row.get('text') or '').strip()}").strip()
        for row in corpus_ds
    ]

    model = DenseRetriever(args.backbone).to(args.device).eval()
    if args.checkpoint != args.backbone:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.validate_checkpoint(payload)
        model.encoder.load_state_dict(payload["encoder"], strict=True)
    q_emb = _encode_all(model, [all_queries[qid] for qid in qids], True, args.device)
    d_emb = _encode_all(model, doctexts, False, args.device)
    values, positions = _exact_topk_blockwise(
        q_emb, d_emb, args.device, topk=1000, query_batch=32, doc_batch=50_000,
    )
    run = {
        qid: {
            docids[int(pos)]: float(score)
            for score, pos in zip(values[row], positions[row], strict=True)
        }
        for row, qid in enumerate(qids)
    }
    measures = [nDCG @ 10, AP @ 100, R @ 100]
    aggregate = calc_aggregate(measures, qrels, run)
    per_query = {
        measure.query_id: float(measure.value)
        for measure in iter_calc([nDCG @ 10], qrels, run)
    }
    result = {
        "benchmark": source["benchmark"], "split": args.split,
        "metrics": {
            "nDCG@10": float(aggregate[nDCG @ 10]),
            "MAP@100": float(aggregate[AP @ 100]),
            "Recall@100": float(aggregate[R @ 100]),
        },
        "n_queries": len(qids), "n_docs": len(docids),
        "protocol": {"retrieval": "exact full-corpus dot-product", "topk": 1000},
        "data": {
            "corpus": source["corpus"],
            "corpus_revision": source["corpus_revision"],
            "qrels": source["qrels"],
            "qrels_revision": source["qrels_revision"],
        },
        "model": model.metadata(),
        "checkpoint": checkpoint_identity(
            args.checkpoint, args.backbone, model.metadata()
        ),
        "per_query": per_query,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(result, handle)
    os.replace(tmp, out)
    print(json.dumps(result["metrics"], indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
