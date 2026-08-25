"""MIRACL loading for evaluation + MS MARCO triples for English fine-tuning.

MIRACL gives multilingual retrieval with per-language dev qrels; we use it to
measure zero-shot degradation on low-resource languages after English-heavy
fine-tuning (the wash-out we study).
"""

from __future__ import annotations

from collections.abc import Iterator

from datasets import load_dataset

# MIRACL retrieval eval uses low-resource languages with tractable corpora
# (en/fr corpora are ~33M/15M passages — infeasible and beside the point; the
# study is about low-resource degradation). en/fr are used for FLORES alignment.
MIRACL_LANGS = ["sw", "te", "bn", "yo"]  # sw≈131k, bn≈297k, te≈518k, yo≈49k

DATASET_REVISIONS = {
    "miracl/miracl": "5be20db9509754dadad47689368639fcec739c00",
    "miracl/miracl-corpus": "d921ec7e349ce0d28daf30b2da9da5ee698bef0d",
    "castorini/mr-tydi": "1d43c80218d06d0ef80f5b172ccabd848b948bc1",
    "castorini/mr-tydi-corpus":
        "3a3aa212bbe94a8cc0dc858710a3dad49d532054",
    "sentence-transformers/msmarco-msmarco-distilbert-base-tas-b":
        "e63dd8397db956cdde78e5e18c0d734585874db2",
    "sentence-transformers/natural-questions":
        "f9e894e1081e206e577b4eaa9ee6de2b06ae6f17",
}


# Mr.TyDi is MIRACL's predecessor and shares its schema and several of its
# languages, so it serves as a second benchmark without changing the setting.
MRTYDI_NAME = {
    "sw": "swahili", "te": "telugu", "bn": "bengali", "fi": "finnish",
    "id": "indonesian", "ar": "arabic", "ru": "russian", "ko": "korean",
    "ja": "japanese", "th": "thai", "en": "english",
}


def load_mrtydi_eval(lang: str, split: str = "test"):
    """Return (queries, qrels) for Mr.TyDi, same shape as load_miracl_eval."""
    ds = load_dataset("castorini/mr-tydi", MRTYDI_NAME[lang], split=split,
                      revision=DATASET_REVISIONS["castorini/mr-tydi"],
                      trust_remote_code=True)
    queries, qrels = {}, {}
    for row in ds:
        qid = str(row["query_id"])
        queries[qid] = row["query"]
        qrels[qid] = {str(p["docid"]): 1 for p in row["positive_passages"]}
    return queries, qrels


def load_mrtydi_corpus(lang: str, limit: int | None = None):
    ds = load_dataset("castorini/mr-tydi-corpus", MRTYDI_NAME[lang],
                      split="train", trust_remote_code=True,
                      revision=DATASET_REVISIONS["castorini/mr-tydi-corpus"],
                      streaming=limit is not None)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        title, text = row.get("title", ""), row.get("text", "")
        yield str(row["docid"]), (f"{title} {text}".strip() if title else text)


def load_miracl_eval(lang: str, split: str = "dev"):
    """Return (queries: dict[qid,text], qrels: dict[qid,dict[docid,rel]])."""
    ds = load_dataset(
        "miracl/miracl", lang, split=split,
        revision=DATASET_REVISIONS["miracl/miracl"],
        trust_remote_code=True,
    )
    queries, qrels = {}, {}
    for row in ds:
        qid = str(row["query_id"])
        queries[qid] = row["query"]
        rel = {}
        for p in row["positive_passages"]:
            rel[str(p["docid"])] = 1
        qrels[qid] = rel
    return queries, qrels


def load_miracl_corpus(lang: str, limit: int | None = None) -> Iterator[tuple[str, str]]:
    """Yield (docid, text) passages for a language's corpus."""
    ds = load_dataset("miracl/miracl-corpus", lang, split="train",
                      revision=DATASET_REVISIONS["miracl/miracl-corpus"],
                      trust_remote_code=True, streaming=limit is not None)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        title = row.get("title", "")
        text = row.get("text", "")
        yield str(row["docid"]), (f"{title} {text}".strip() if title else text)


def miracl_train_triples(langs: list[str], per_lang_limit: int | None = None,
                         split: str = "dev") -> Iterator[tuple[str, str, str]]:
    """Multilingual (query, positive, negative) triples from MIRACL, interleaved
    across ``langs``. Adds multilingual retrieval signal while keeping the
    low-resource eval languages strictly held out (zero-shot). Uses the ``dev``
    split by default (the ``train`` split fails to generate in this datasets
    version); training langs never overlap eval langs, so no leakage."""
    import random

    pools = []
    for lang in langs:
        try:
            ds = load_dataset("miracl/miracl", lang, split=split,
                              revision=DATASET_REVISIONS["miracl/miracl"],
                              trust_remote_code=True)
        except Exception as e:  # e.g. surprise langs (de, yo) have no train split
            print(f"[skip train lang {lang}]: {str(e)[:60]}", flush=True)
            continue
        rows = []
        for i, row in enumerate(ds):
            if per_lang_limit and i >= per_lang_limit:
                break
            pos = row["positive_passages"]
            neg = row["negative_passages"]
            if pos and neg:
                rows.append((row["query"], pos[0]["text"], neg[0]["text"]))
        pools.append(rows)
    rng = random.Random(0)
    # Round-robin interleave so no single language dominates early training.
    idx = [0] * len(pools)
    order = list(range(len(pools)))
    while any(idx[k] < len(pools[k]) for k in order):
        rng.shuffle(order)
        for k in order:
            if idx[k] < len(pools[k]):
                yield pools[k][idx[k]]
                idx[k] += 1


def nq_pairs(limit: int | None = None) -> Iterator[tuple[str, str, str]]:
    """English (query, positive, negative) from Natural Questions.

    NQ is built over Wikipedia, the same domain as the MIRACL evaluation, while
    MS MARCO is web text. Fine-tuning on each in turn separates cross-lingual
    forgetting from ordinary domain shift: if the damage is mostly the latter,
    the in-domain English source should cause much less of it.

    Negatives are drawn from other queries' answers (in-batch style), since the
    pair dataset ships no explicit negatives.
    """
    ds = load_dataset("sentence-transformers/natural-questions", split="train",
                      revision=DATASET_REVISIONS[
                          "sentence-transformers/natural-questions"
                      ],
                      streaming=True)
    buf: list[tuple[str, str]] = []
    yielded = 0
    for row in ds:
        buf.append((row["query"], row["answer"]))
        if len(buf) >= 2:
            q, pos = buf[-1]
            _, neg = buf[-2]
            yield q, pos, neg
            yielded += 1
            # Keep the API consistent with ``msmarco_triples``: limit counts
            # yielded triples, not raw rows. The old cutoff produced limit-1
            # triples and silently stopped a nominal 3k-step BS32 run at 2,999.
            if limit is not None and yielded >= limit:
                break


def msmarco_triples(limit: int | None = None) -> Iterator[tuple[str, str, str]]:
    """English (query, positive_passage, negative_passage) triples for training."""
    ds = load_dataset("sentence-transformers/msmarco-msmarco-distilbert-base-tas-b",
                      "triplet", split="train",
                      revision=DATASET_REVISIONS[
                          "sentence-transformers/"
                          "msmarco-msmarco-distilbert-base-tas-b"
                      ],
                      streaming=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        yield row["query"], row["positive"], row["negative"]
