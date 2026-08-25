"""FLORES-200 parallel sentences: preservation anchors + the alignment diagnostic.

Cross-lingual alignment is measured as parallel-sentence retrieval accuracy
(xsim): for each English sentence, is its true translation the nearest neighbour
among all candidates in the other language? A drop after English fine-tuning is
the wash-out signal.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# MIRACL lang -> FLORES-200 code.
FLORES_CODE = {
    "en": "eng_Latn", "fr": "fra_Latn", "sw": "swh_Latn",
    "te": "tel_Telu", "bn": "ben_Beng", "yo": "yor_Latn",
    # mid-resource languages, for testing whether the findings hold when the
    # target is not extremely low-resource
    "fi": "fin_Latn", "id": "ind_Latn", "ru": "rus_Cyrl",
    "ko": "kor_Hang", "ar": "arb_Arab", "hi": "hin_Deva",
    "th": "tha_Thai", "fa": "pes_Arab", "ja": "jpn_Jpan", "zh": "zho_Hans",
    "de": "deu_Latn", "es": "spa_Latn",
}
FLORES_REVISION = "9660f10339cfc46a369a4d95fccb301a739c3fa8"


def load_flores(langs: list[str], split: str = "devtest") -> dict[str, list[str]]:
    """Return {lang: [sentences]} parallel by index across languages."""
    from datasets import load_dataset

    out: dict[str, list[str]] = {}
    for lang in langs:
        code = FLORES_CODE[lang]
        ds = load_dataset("Muennighoff/flores200", code, split=split,
                          revision=FLORES_REVISION,
                          trust_remote_code=True)
        out[lang] = [r["sentence"] for r in ds]
    return out


@torch.no_grad()
def alignment_accuracy(model, sents: dict[str, list[str]], device,
                       pivot: str = "en") -> dict[str, float]:
    """Top-1 parallel-retrieval accuracy en->X for each language X (xsim)."""
    from .eval import _encode_all

    # xsim is a cosine-space alignment diagnostic, independent of whether the
    # retriever's production scoring function uses cosine or native dot.
    piv = F.normalize(
        _encode_all(model, sents[pivot], is_query=False, device=device).to(device),
        dim=-1,
    )
    acc = {}
    n = piv.size(0)
    gold = torch.arange(n, device=device)
    for lang, texts in sents.items():
        if lang == pivot:
            continue
        emb = F.normalize(
            _encode_all(model, texts, is_query=False, device=device).to(device),
            dim=-1,
        )
        pred = (piv @ emb.T).argmax(-1)
        acc[f"{pivot}-{lang}"] = (pred == gold).float().mean().item()
    return acc
