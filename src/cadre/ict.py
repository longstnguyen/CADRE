"""Self-supervised retrieval signal in the target languages (no labels, no MT).

Inverse Cloze Task (ICT): a sentence pulled out of a passage is a pseudo-query,
the remaining passage is its positive. Hard negatives are mined with the already
aligned base model — using alignment as a *tool* (to find confusable passages)
rather than as an optimisation *target*, which our experiments showed fails.
"""

from __future__ import annotations

import random
import re

import torch

from .data import load_miracl_corpus

_SENT = re.compile(r"(?<=[.!?۔।])\s+")


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT.split(text) if len(s.strip()) > 20]
    return parts


def build_ict_pairs(langs: list[str], per_lang: int = 4000,
                    seed: int = 0) -> list[tuple[str, str, str]]:
    """Return (pseudo_query, positive_passage, lang) triples from raw corpora."""
    rng = random.Random(seed)
    out = []
    for lang in langs:
        n = 0
        for _docid, text in load_miracl_corpus(lang, limit=per_lang * 4):
            sents = _split_sentences(text)
            if len(sents) < 2:
                continue
            i = rng.randrange(len(sents))
            query = sents[i]
            positive = " ".join(sents[:i] + sents[i + 1:])  # rest of the passage
            if len(positive) < 50:
                continue
            out.append((query, positive, lang))
            n += 1
            if n >= per_lang:
                break
        print(f"  ICT {lang}: {n} pairs", flush=True)
    rng.shuffle(out)
    return out


@torch.no_grad()
def mine_hard_negatives(model, pairs, device, topk: int = 4,
                        batch_size: int = 256, cross_lingual: bool = False,
                        extra_passages: list[str] | None = None) -> list[list[str]]:
    """For each pseudo-query, find confusable passages using the aligned base
    model (alignment as a tool, not as an objective).

    ``cross_lingual=False`` restricts negatives to the query's own language. That
    admits a degenerate solution: pushing the languages into disjoint clusters
    costs the objective nothing, so the shared space collapses (measured:
    alignment 0.964 -> 0.56, en-yo 0.839 -> 0.24).

    ``cross_lingual=True`` draws negatives from every language at once (plus
    ``extra_passages``, e.g. English). Separating languages then stops helping —
    to rank against a confusable passage in another language the model must keep
    one comparable semantic metric. Discrimination and alignment become the same
    objective instead of competing ones.
    """
    from .eval import _encode_all

    negs: list[list[str]] = [[] for _ in pairs]
    by_lang: dict[str, list[int]] = {}
    for i, (_q, _p, lang) in enumerate(pairs):
        by_lang.setdefault("__all__" if cross_lingual else lang, []).append(i)

    for lang, idxs in by_lang.items():
        passages = [pairs[i][1] for i in idxs]
        queries = [pairs[i][0] for i in idxs]
        if extra_passages:  # e.g. English — the language the shared space is anchored on
            passages = passages + list(extra_passages)
        p_emb = _encode_all(model, passages, False, device, batch_size).to(device)
        q_emb = _encode_all(model, queries, True, device, batch_size)
        for j in range(0, len(idxs), 512):
            chunk = q_emb[j:j + 512].to(device)
            sims = chunk @ p_emb.T                       # (b, N)
            for r in range(chunk.size(0)):
                gold = j + r
                sims[r, gold] = -1e4                     # exclude own positive
            top = sims.topk(topk, dim=-1).indices.cpu()
            for r in range(chunk.size(0)):
                negs[idxs[j + r]] = [passages[k] for k in top[r].tolist()]
        print(f"  mined hard negatives for {lang}: {len(idxs)}", flush=True)
    return negs
