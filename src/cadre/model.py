"""Backbone-aware multilingual dense-retriever wrapper.

Pooling, prefixes, input normalization, and output normalization are part of a
retriever's scoring function, not interchangeable implementation details.  The
defaults below follow each upstream model's documented inference recipe while
keeping the study-wide 192-token budget explicit and configurable.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

# E5 models expect these instruction prefixes. Other backbones do not use any,
# and prepending E5's would corrupt their inputs -- so prefixes are looked up
# per model rather than applied globally.
QUERY_PREFIX = "query: "
DOC_PREFIX = "passage: "

_PREFIXES = {
    "intfloat/multilingual-e5-base": (QUERY_PREFIX, DOC_PREFIX),
    "intfloat/multilingual-e5-small": (QUERY_PREFIX, DOC_PREFIX),
    "intfloat/multilingual-e5-large": (QUERY_PREFIX, DOC_PREFIX),
    # Arctic Embed 2.0's upstream Transformers recipe uses a query-only
    # ``query: `` prefix. Documents are intentionally left unprefixed.
    "Snowflake/snowflake-arctic-embed-l-v2.0": (QUERY_PREFIX, ""),
}

_QWEN_RETRIEVAL_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that "
    "answer the query\nQuery:"
)
_HARRIER_RETRIEVAL_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that "
    "answer the query\nQuery: "
)

_MODEL_REVISIONS = {
    "intfloat/multilingual-e5-small":
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "intfloat/multilingual-e5-base":
        "d128750597153bb5987e10b1c3493a34e5a4502a",
    "intfloat/multilingual-e5-large":
        "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
    "facebook/mcontriever-msmarco":
        "9ff6abed2c2fdf32bbbd8b4e98fb10160e317375",
    "BAAI/bge-m3":
        "5617a9f61b028005a4858fdac845db406aefb181",
    "Alibaba-NLP/gte-multilingual-base":
        "9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
    "Qwen/Qwen3-Embedding-0.6B":
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "Snowflake/snowflake-arctic-embed-l-v2.0":
        "ac6544c8a46e00af67e330e85a9028c66b8cfd9a",
    "microsoft/harrier-oss-v1-270m":
        "31de22b673913c7d658c0f03f792d77c2dcf8ebd",
}


# Pooling is not universal: E5 and Contriever mean-pool, BGE-M3 uses the CLS
# token. Mean-pooling a CLS model silently degrades it, which would look like
# "the phenomenon does not generalise" when it is really a wiring bug.
_CLS_POOLED = (
    "bge-m3", "bge-multilingual", "gte-multilingual",
    "snowflake-arctic-embed",
)
_LAST_TOKEN_POOLED = ("qwen3-embedding", "harrier-oss-v1")

# Contriever's official multilingual evaluation normalizes a small set of
# punctuation/control characters before tokenization. This is a compact,
# behavior-compatible implementation of facebookresearch/contriever's
# src/normalize_text.py (which in turn credits ChemDataExtractor).
_DELETE_CONTROLS = str.maketrans("", "", "".join(
    chr(i) for i in (
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        0x0E, 0x0F, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
        0x17, 0x18, 0x19, 0x1A, 0x1B,
    )
))
_CONTRIEVER_TRANSLATE = str.maketrans({
    "\u000b": " ", "\u000c": " ", "\u0085": " ",
    "‐": "-", "‑": "-", "⁃": "-", "‒": "-", "–": "-", "—": "-",
    "―": "-", "−": "-", "－": "-", "⁻": "-", "\u00ad": "",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "՚": "'", "Ꞌ": "'",
    "ꞌ": "'", "＇": "'", "`": "'", "´": "'", "′": "'", "‵": "'",
    "″": "''", "‶": "''", "‴": "'''", "‷": "'''", "⁗": "''''",
    "…": "...", "⁄": "/", "∕": "/",
})


def pooling_for(model_name: str) -> str:
    n = model_name.lower()
    if any(k in n for k in _LAST_TOKEN_POOLED):
        return "last_token"
    return "cls" if any(k in n for k in _CLS_POOLED) else "mean"


def prefixes_for(model_name: str) -> tuple[str, str]:
    """(query_prefix, doc_prefix); empty strings for backbones without them."""
    if model_name in _PREFIXES:
        return _PREFIXES[model_name]
    return ("query: ", "passage: ") if "e5" in model_name.lower() else ("", "")


def revision_for(model_name: str) -> str | None:
    """Frozen Hugging Face revision for a confirmatory backbone."""
    return _MODEL_REVISIONS.get(model_name)


def contriever_normalize_text(text: str) -> str:
    """Normalize the characters handled by Contriever's official evaluator."""
    return text.translate(_DELETE_CONTROLS).translate(_CONTRIEVER_TRANSLATE)


def mean_pool(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    mask = attn_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)


def last_token_pool(last_hidden: torch.Tensor,
                    attn_mask: torch.Tensor) -> torch.Tensor:
    """Pool the final non-padding token, matching Qwen3-Embedding upstream."""
    if bool((attn_mask[:, -1].sum() == attn_mask.shape[0]).item()):
        return last_hidden[:, -1]
    sequence_lengths = attn_mask.sum(dim=1) - 1
    rows = torch.arange(last_hidden.shape[0], device=last_hidden.device)
    return last_hidden[rows, sequence_lengths]


class DenseRetriever(nn.Module):
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-base",
        *,
        scoring_profile: str | None = None,
        max_len: int | None = None,
    ) -> None:
        super().__init__()
        profile = scoring_profile or os.environ.get("CLIR_SCORING_PROFILE", "upstream")
        if profile not in {"upstream", "legacy_cosine"}:
            raise ValueError(f"unknown CLIR scoring profile: {profile}")
        self.scoring_profile = profile
        self.model_name = model_name
        self.model_revision = revision_for(model_name)
        self.is_contriever = "contriever" in model_name.lower()
        # The old study wrapper normalized every output and did no Contriever
        # text preprocessing. Keep it available only to reproduce legacy
        # artifacts; new confirmatory runs use the upstream recipe.
        self.normalize_embeddings = not (
            self.is_contriever and profile == "upstream"
        )
        self.normalize_text = self.is_contriever and profile == "upstream"
        self.pooling = pooling_for(model_name)

        # some multilingual retrievers (e.g. gte-multilingual) ship custom
        # modelling code and refuse to load without this
        self.tokenizer = AutoTokenizer.from_pretrained(model_name,
                                                       revision=self.model_revision,
                                                       trust_remote_code=True)
        if "qwen3-embedding" in self.model_name.lower():
            # Qwen's official Transformers example explicitly requests left
            # padding. Harrier's pinned tokenizer explicitly requests right
            # padding, so last-token models must not share one global setting.
            self.tokenizer.padding_side = "left"
        elif "harrier-oss-v1" in self.model_name.lower():
            self.tokenizer.padding_side = "right"
        self.encoder = AutoModel.from_pretrained(model_name,
                                                 revision=self.model_revision,
                                                 trust_remote_code=True)
        self.max_len = max_len or int(os.environ.get("CLIR_MAX_LEN", "192"))
        if self.max_len <= 0:
            raise ValueError("max_len must be positive")
        self.query_prefix, self.doc_prefix = prefixes_for(model_name)

    def prepare_texts(self, texts: list[str], is_query: bool) -> list[str]:
        name = self.model_name.lower()
        if "qwen3-embedding" in name and is_query:
            return [_QWEN_RETRIEVAL_INSTRUCTION + text for text in texts]
        if "harrier-oss-v1" in name and is_query:
            return [_HARRIER_RETRIEVAL_INSTRUCTION + text for text in texts]
        prefix = self.query_prefix if is_query else self.doc_prefix
        out = [prefix + text for text in texts]
        if self.normalize_text:
            out = [contriever_normalize_text(text) for text in out]
        return out

    def finish_pooling(self, emb: torch.Tensor) -> torch.Tensor:
        return F.normalize(emb, dim=-1) if self.normalize_embeddings else emb

    def encode(self, texts: list[str], is_query: bool, device=None) -> torch.Tensor:
        batch = self.tokenizer(
            self.prepare_texts(texts, is_query),
            padding=True, truncation=True, max_length=self.max_len,
            return_tensors="pt",
        )
        if device is not None:
            batch = {k: v.to(device) for k, v in batch.items()}
        out = self.encoder(**batch).last_hidden_state
        if self.pooling == "cls":
            emb = out[:, 0]
        elif self.pooling == "last_token":
            emb = last_token_pool(out, batch["attention_mask"])
        else:
            emb = mean_pool(out, batch["attention_mask"])
        return self.finish_pooling(emb)

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        """Token-id path (for training loops that pre-tokenize)."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        if self.pooling == "cls":
            emb = h[:, 0]
        elif self.pooling == "last_token":
            emb = last_token_pool(h, attention_mask)
        else:
            emb = mean_pool(h, attention_mask)
        return self.finish_pooling(emb)

    def metadata(self) -> dict[str, object]:
        metadata = {
            "backbone": self.model_name,
            "model_revision": self.model_revision,
            "scoring_profile": self.scoring_profile,
            "pooling": self.pooling,
            "normalize_embeddings": self.normalize_embeddings,
            "normalize_text": self.normalize_text,
            "max_len": self.max_len,
        }
        # Persist the Harrier correction so legacy left-padded checkpoints are
        # rejected rather than silently mixed into the right-padded rerun.
        if "harrier-oss-v1" in self.model_name.lower():
            metadata["padding_side"] = self.tokenizer.padding_side
        return metadata

    def validate_checkpoint(self, checkpoint: object) -> None:
        """Reject silent reuse of legacy Contriever checkpoints.

        Encoder weights trained with normalized cosine logits cannot be treated
        as though they were trained with Contriever's native dot-product logits.
        Older E5/BGE checkpoints remain compatible because their scoring recipe
        did not change.
        """
        if not isinstance(checkpoint, dict):
            return
        metadata = checkpoint.get("metadata")
        if metadata is None:
            if self.is_contriever and self.scoring_profile == "upstream":
                raise ValueError(
                    "Contriever checkpoint has no scoring metadata; it may be a "
                    "legacy cosine-trained artifact. Re-train it with the "
                    "upstream profile or set CLIR_SCORING_PROFILE=legacy_cosine "
                    "only for an explicitly labeled legacy reproduction."
                )
            return
        expected = self.metadata()
        mismatches = {
            key: (metadata.get(key), expected[key])
            for key in (
                "backbone", "scoring_profile", "pooling",
                "normalize_embeddings", "normalize_text", "max_len",
            )
            if metadata.get(key) != expected[key]
        }
        if "model_revision" in metadata:
            if metadata["model_revision"] != expected["model_revision"]:
                mismatches["model_revision"] = (
                    metadata["model_revision"], expected["model_revision"]
                )
        if "padding_side" in expected:
            if metadata.get("padding_side") != expected["padding_side"]:
                mismatches["padding_side"] = (
                    metadata.get("padding_side"), expected["padding_side"]
                )
        if mismatches:
            raise ValueError(f"checkpoint/model metadata mismatch: {mismatches}")

    def encoder_state_dict(self) -> dict:
        return self.encoder.state_dict()
