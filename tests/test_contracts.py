from __future__ import annotations

import torch

from cadre.eval import _exact_topk_blockwise
from cadre.model import last_token_pool, mean_pool, pooling_for, prefixes_for


def test_exact_blockwise_topk_matches_dense_scores() -> None:
    generator = torch.Generator().manual_seed(7)
    queries = torch.randn(5, 8, generator=generator)
    documents = torch.randn(17, 8, generator=generator)
    expected_values, expected_indices = (queries @ documents.T).topk(6, dim=1)
    values, indices = _exact_topk_blockwise(
        queries, documents, "cpu", topk=6, query_batch=2, doc_batch=4
    )
    assert torch.equal(indices, expected_indices)
    assert torch.allclose(values, expected_values)


def test_pooling_respects_attention_mask() -> None:
    hidden = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [99.0, 99.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.equal(mean_pool(hidden, mask), torch.tensor([[2.0, 1.0]]))
    assert torch.equal(last_token_pool(hidden, mask), torch.tensor([[3.0, 2.0]]))


def test_backbone_recipes_are_not_applied_globally() -> None:
    assert pooling_for("intfloat/multilingual-e5-base") == "mean"
    assert pooling_for("BAAI/bge-m3") == "cls"
    assert pooling_for("Qwen/Qwen3-Embedding-0.6B") == "last_token"
    assert prefixes_for("intfloat/multilingual-e5-base") == ("query: ", "passage: ")
    assert prefixes_for("BAAI/bge-m3") == ("", "")
