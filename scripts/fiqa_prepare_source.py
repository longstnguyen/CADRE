"""Prepare source-only dense hard negatives for the official BEIR FiQA train split.

No multilingual labels or evaluations are touched.  The frozen E5 baseline
mines one non-relevant document per train query from the complete FiQA corpus;
every judged positive then forms a reproducible (query, positive, negative)
training triple represented by IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from cadre import DenseRetriever
from cadre.eval import _encode_all, _exact_topk_blockwise

SOURCE_SPECS = {
    "fiqa": {
        "corpus": "BeIR/fiqa",
        "corpus_revision": "979c07a7cb5ccc6ca009792241fa1250b98055dd",
        "qrels": "BeIR/fiqa-qrels",
        "qrels_revision": "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
        "benchmark": "BEIR FiQA",
    },
    "nfcorpus": {
        "corpus": "BeIR/nfcorpus",
        "corpus_revision": "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "qrels": "BeIR/nfcorpus-qrels",
        "qrels_revision": "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
        "benchmark": "BEIR NF-Corpus",
    },
}

# Backward-compatible FiQA constants imported by existing runners.
CORPUS = SOURCE_SPECS["fiqa"]["corpus"]
CORPUS_REVISION = SOURCE_SPECS["fiqa"]["corpus_revision"]
QRELS = SOURCE_SPECS["fiqa"]["qrels"]
QRELS_REVISION = SOURCE_SPECS["fiqa"]["qrels_revision"]
BACKBONE = "intfloat/multilingual-e5-base"


def atomic_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle)
    os.replace(tmp, path)


def payload_hash(rows: list[dict[str, str]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        for key in ("query_id", "positive_id", "negative_id"):
            raw = row[key].encode()
            h.update(len(raw).to_bytes(8, "big"))
            h.update(raw)
    return h.hexdigest()


def balanced_positive_cap(
    rows: list[tuple[str, str]], cap: int,
) -> list[tuple[str, str]]:
    """Round-robin positives across queries before applying a fixed budget."""
    if cap <= 0 or len(rows) <= cap:
        return rows
    grouped: dict[str, list[str]] = defaultdict(list)
    for qid, docid in rows:
        grouped[qid].append(docid)
    selected: list[tuple[str, str]] = []
    depth = 0
    qids = sorted(grouped)
    while len(selected) < cap:
        added = False
        for qid in qids:
            if depth < len(grouped[qid]):
                selected.append((qid, grouped[qid][depth]))
                added = True
                if len(selected) == cap:
                    break
        if not added:
            break
        depth += 1
    if len(selected) != cap:
        raise RuntimeError(f"positive cap requested {cap}, selected {len(selected)}")
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=sorted(SOURCE_SPECS), default="fiqa")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument(
        "--max_positive_pairs", type=int, default=0,
        help="deterministic query-balanced cap; zero keeps every positive",
    )
    args = ap.parse_args()

    source = SOURCE_SPECS[args.source]
    corpus_name = source["corpus"]
    corpus_revision = source["corpus_revision"]
    qrels_name = source["qrels"]
    qrels_revision = source["qrels_revision"]
    if args.topk <= 0 or args.max_positive_pairs < 0:
        raise ValueError("topk must be positive and max_positive_pairs non-negative")
    if args.out is None:
        args.out = (
            "artifacts/confirmatory/fiqa_source/train_hardneg_ids.json"
            if args.source == "fiqa" else
            f"artifacts/confirmatory/{args.source}_source/train_hardneg_ids.json"
        )

    corpus_ds = load_dataset(
        corpus_name, "corpus", split="corpus", revision=corpus_revision,
    )
    query_ds = load_dataset(
        corpus_name, "queries", split="queries", revision=corpus_revision,
    )
    qrel_splits = load_dataset(qrels_name, revision=qrels_revision)
    doc_ids = [str(row["_id"]) for row in corpus_ds]
    doc_id_set = set(doc_ids)
    doc_texts = [
        (f"{str(row.get('title') or '').strip()} {str(row.get('text') or '').strip()}").strip()
        for row in corpus_ds
    ]
    queries = {str(row["_id"]): str(row["text"]) for row in query_ds}

    relevant: dict[str, set[str]] = defaultdict(set)
    positive_rows: list[tuple[str, str]] = []
    for row in qrel_splits["train"]:
        if int(row["score"]) > 0:
            qid, docid = str(row["query-id"]), str(row["corpus-id"])
            relevant[qid].add(docid)
            positive_rows.append((qid, docid))
    positive_rows = balanced_positive_cap(positive_rows, args.max_positive_pairs)
    # Recompute relevance after capping only for training-positive masking. The
    # miner still excludes every judged positive below via all_relevant.
    selected_relevant: dict[str, set[str]] = defaultdict(set)
    for qid, docid in positive_rows:
        selected_relevant[qid].add(docid)
    train_qids = sorted(selected_relevant)
    val_qids = {str(row["query-id"]) for row in qrel_splits["validation"]}
    test_qids = {str(row["query-id"]) for row in qrel_splits["test"]}
    assert not (set(train_qids) & val_qids)
    assert not (set(train_qids) & test_qids)
    assert all(qid in queries for qid in train_qids)
    assert all(docid in doc_id_set for _, docid in positive_rows)

    model = DenseRetriever(BACKBONE).to(args.device).eval()
    q_emb = _encode_all(model, [queries[qid] for qid in train_qids], True, args.device)
    d_emb = _encode_all(model, doc_texts, False, args.device)
    _, ranked = _exact_topk_blockwise(
        q_emb, d_emb, args.device, topk=args.topk,
        query_batch=32, doc_batch=50_000,
    )
    negative: dict[str, str] = {}
    for row, qid in enumerate(train_qids):
        for position in ranked[row].tolist():
            candidate = doc_ids[position]
            if candidate not in relevant[qid]:
                negative[qid] = candidate
                break
        if qid not in negative:
            negative[qid] = next(docid for docid in doc_ids if docid not in relevant[qid])

    triples = [
        {"query_id": qid, "positive_id": pos, "negative_id": negative[qid]}
        for qid, pos in positive_rows
    ]
    out = Path(args.out)
    atomic_json({
        "protocol": {
            "source": args.source,
            "source_only": True,
            "miner": BACKBONE,
            "miner_revision": model.model_revision,
            "retrieval": "exact full-corpus dense top-k",
            "topk": args.topk,
            "negative_policy": "highest-ranked non-relevant train document",
            "multilingual_labels_or_metrics_used": False,
        },
        "data": {
            "benchmark": source["benchmark"],
            "corpus": corpus_name,
            "corpus_revision": corpus_revision,
            "qrels": qrels_name,
            "qrels_revision": qrels_revision,
            "qrels_split": "train",
            "n_corpus": len(doc_ids),
            "n_train_queries": len(train_qids),
            "n_positive_rows": len(positive_rows),
            "positive_cap": args.max_positive_pairs,
            "positive_cap_policy": (
                "round-robin across sorted query IDs"
                if args.max_positive_pairs else "all positive qrels"
            ),
        },
        "triples_sha256": payload_hash(triples),
        "triples": triples,
    }, out)
    out.with_name("PREPARED").touch()
    print(
        f"{args.source.upper()}_SOURCE_PREPARED "
        f"queries={len(train_qids)} triples={len(triples)} -> {out}"
    )


if __name__ == "__main__":
    main()
