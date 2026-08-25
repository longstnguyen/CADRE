"""Encode a MIRACL corpus, retrieve, and score nDCG@10 / Recall@100."""

from __future__ import annotations

import torch
from ir_measures import RR, R, calc_aggregate, iter_calc, nDCG

from .data import (
    DATASET_REVISIONS,
    load_miracl_corpus,
    load_miracl_eval,
    load_mrtydi_corpus,
    load_mrtydi_eval,
)
from .model import DenseRetriever


@torch.no_grad()
def _encode_all(model: DenseRetriever, texts: list[str], is_query: bool,
                device, batch_size: int | None = None) -> torch.Tensor:
    import os
    if batch_size is None:
        batch_size = int(os.environ.get("CLIR_ENCODE_BATCH_SIZE", "256"))
    if batch_size <= 0:
        raise ValueError("encoding batch size must be positive")
    if not texts:
        raise ValueError("cannot encode an empty text collection")

    # Preallocate the final CPU tensor instead of collecting every batch and
    # calling torch.cat.  The latter briefly holds two full copies of a corpus
    # embedding matrix and can exceed the 62-GiB host RAM on Mr.TyDi ru/ja.
    # Slice copies preserve the exact float32 values, order, and downstream
    # exact-top-k protocol while bounding the extra embedding memory to one
    # encoder batch.
    embs: torch.Tensor | None = None
    use_amp = str(device).startswith("cuda")
    amp_dtype = (torch.bfloat16
                 if use_amp and torch.cuda.is_bf16_supported()
                 else torch.float16)
    for i in range(0, len(texts), batch_size):
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            e = model.encode(texts[i:i + batch_size], is_query, device)
        batch = e.float().cpu()
        if batch.ndim != 2:
            raise ValueError("encoder output must be rank-2")
        if embs is None:
            embs = torch.empty(
                (len(texts), batch.shape[1]), dtype=batch.dtype,
                device="cpu",
            )
        elif batch.shape[1] != embs.shape[1]:
            raise ValueError("encoder output dimension changed between batches")
        embs[i:i + len(batch)].copy_(batch)
    assert embs is not None
    return embs


@torch.no_grad()
def _exact_topk_blockwise(
    q_emb: torch.Tensor,
    d_emb: torch.Tensor,
    device,
    *,
    topk: int,
    query_batch: int,
    doc_batch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact global dot-product top-k without placing all documents on GPU.

    Each document is scored against every query.  After each document block,
    its local top-k is merged with the running global top-k, which is
    mathematically equivalent to taking top-k over the concatenated full score
    matrix.  Keeping only one document block on the device bounds retrieval
    memory independently of corpus size.
    """
    if q_emb.ndim != 2 or d_emb.ndim != 2:
        raise ValueError("query and document embeddings must be rank-2")
    if q_emb.shape[1] != d_emb.shape[1]:
        raise ValueError("query/document embedding dimensions must match")
    if query_batch <= 0 or doc_batch <= 0:
        raise ValueError("retrieval query/document batch sizes must be positive")
    if topk <= 0:
        raise ValueError("topk must be positive")
    if len(d_emb) == 0:
        raise ValueError("cannot retrieve from an empty corpus")

    k = min(topk, len(d_emb))
    queries_dev = q_emb.to(device)
    best_vals = torch.full((len(q_emb), k), -torch.inf, dtype=q_emb.dtype)
    best_idx = torch.full((len(q_emb), k), -1, dtype=torch.long)

    for doc_start in range(0, len(d_emb), doc_batch):
        docs_dev = d_emb[doc_start:doc_start + doc_batch].to(device)
        chunk_k = min(k, len(docs_dev))
        for query_start in range(0, len(q_emb), query_batch):
            query_end = min(query_start + query_batch, len(q_emb))
            scores = queries_dev[query_start:query_end] @ docs_dev.T
            vals, idx = scores.topk(chunk_k, dim=1)
            idx = idx + doc_start

            old_vals = best_vals[query_start:query_end].to(device)
            old_idx = best_idx[query_start:query_end].to(device)
            candidate_vals = torch.cat((old_vals, vals), dim=1)
            candidate_idx = torch.cat((old_idx, idx), dim=1)
            merged_vals, positions = candidate_vals.topk(k, dim=1)
            merged_idx = candidate_idx.gather(1, positions)
            best_vals[query_start:query_end] = merged_vals.cpu()
            best_idx[query_start:query_end] = merged_idx.cpu()

        del docs_dev

    return best_vals, best_idx


@torch.no_grad()
def evaluate_language(model: DenseRetriever, lang: str, device,
                      corpus_limit: int | None = None, topk: int = 100) -> dict:
    """Zero-shot retrieval metrics for one MIRACL language."""
    # CLIR_BENCH selects the benchmark; MIRACL stays the default so every
    # previously computed number reproduces unchanged.
    import os
    benchmark = os.environ.get("CLIR_BENCH", "miracl")
    is_mrtydi = benchmark == "mrtydi"
    if is_mrtydi:
        queries, qrels = load_mrtydi_eval(lang)
        corpus_iter = load_mrtydi_corpus(lang, limit=corpus_limit)
    else:
        queries, qrels = load_miracl_eval(lang)
        corpus_iter = load_miracl_corpus(lang, limit=corpus_limit)
    docids, doctexts = [], []
    for docid, text in corpus_iter:
        docids.append(docid)
        doctexts.append(text)

    q_ids = list(queries)
    q_emb = _encode_all(model, [queries[q] for q in q_ids], True, device)
    d_emb = _encode_all(model, doctexts, False, device)
    # The complete document texts are not needed after encoding.  Releasing
    # them before exact retrieval is important on RAM-constrained offload
    # hosts and has no effect on scores or document ordering.
    del doctexts, corpus_iter

    # Exact brute-force native retriever scoring in query/document blocks.
    # E5/BGE outputs are normalized; upstream mContriever intentionally uses
    # raw dot product. Document blocking changes only peak memory, not the set
    # of scores considered or the global top-k.
    run: dict[str, dict[str, float]] = {}
    query_batch = int(os.environ.get("CLIR_RETRIEVAL_QUERY_BATCH", "16"))
    doc_batch = int(os.environ.get("CLIR_RETRIEVAL_DOC_BATCH", "250000"))
    vals, idx = _exact_topk_blockwise(
        q_emb, d_emb, device, topk=topk, query_batch=query_batch,
        doc_batch=doc_batch,
    )
    for row, qid in enumerate(q_ids):
        run[qid] = {
            docids[j]: float(v)
            for v, j in zip(vals[row].tolist(), idx[row].tolist(), strict=True)
        }

    measures = [nDCG @ 10, R @ 100]
    if is_mrtydi:
        # Mr.TyDi's official headline metrics are MRR@100 and Recall@100.
        measures.append(RR @ 100)
    res = calc_aggregate(measures, qrels, run)
    out = {"lang": lang, "nDCG@10": res[nDCG @ 10], "R@100": res[R @ 100],
           "n_queries": len(q_ids), "n_docs": len(docids),
           "benchmark": "Mr.TyDi" if is_mrtydi else "MIRACL",
           "data": {
               "queries_dataset": (
                   "castorini/mr-tydi" if is_mrtydi else "miracl/miracl"
               ),
               "queries_revision": DATASET_REVISIONS[
                   "castorini/mr-tydi" if is_mrtydi else "miracl/miracl"
               ],
               "queries_split": "test" if is_mrtydi else "dev",
               "corpus_dataset": (
                   "castorini/mr-tydi-corpus"
                   if is_mrtydi else "miracl/miracl-corpus"
               ),
               "corpus_revision": DATASET_REVISIONS[
                   "castorini/mr-tydi-corpus"
                   if is_mrtydi else "miracl/miracl-corpus"
               ],
               "corpus_split": "train",
               "corpus_limit": corpus_limit,
           },
           "model": model.metadata()}
    if is_mrtydi:
        out["MRR@100"] = res[RR @ 100]
    # Per-query nDCG@10, so a paired bootstrap over queries can give a CI on the
    # low-resource axis -- important because yo has only 119 queries and every
    # per-language claim otherwise lacks an interval.
    import os
    if os.environ.get("CLIR_PERQUERY"):
        pq = {m.query_id: m.value for m in iter_calc([nDCG @ 10], qrels, run)}
        out["per_query"] = pq
        if is_mrtydi:
            out["per_query_MRR@100"] = {
                m.query_id: m.value for m in iter_calc([RR @ 100], qrels, run)
            }
    return out
