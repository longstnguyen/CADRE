"""Source-only FiQA adaptation with optional frozen-function preservation.

Checkpoint selection is performed later using only official FiQA validation.
This trainer never computes a multilingual metric.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import get_linear_schedule_with_warmup

from cadre import DenseRetriever
from cadre.data import DATASET_REVISIONS, load_miracl_corpus
from cadre.flores import FLORES_REVISION, load_flores
from cadre.losses import language_correlation_loss
from cadre.model import last_token_pool, mean_pool

from fiqa_prepare_source import SOURCE_SPECS


def tok(model: DenseRetriever, texts: list[str], is_query: bool, device: str):
    batch = model.tokenizer(
        model.prepare_texts(texts, is_query), padding=True, truncation=True,
        max_length=model.max_len, return_tensors="pt",
    )
    return batch["input_ids"].to(device), batch["attention_mask"].to(device)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


PRESERVE_LOSSES = ("cosine", "relative_l2", "relational")


def pooled_unnormalized(model: DenseRetriever, input_ids, attention_mask) -> torch.Tensor:
    """Pooled embedding before the deployed L2 normalization."""
    hidden = model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    if model.pooling == "cls":
        return hidden[:, 0]
    if model.pooling == "last_token":
        return last_token_pool(hidden, attention_mask)
    return mean_pool(hidden, attention_mask)


def retention_loss(
    model: DenseRetriever, teacher: DenseRetriever, input_ids, attention_mask,
    kind: str,
) -> torch.Tensor:
    """Document-function retention against the frozen initial encoder.

    ``cosine`` is CADRE.  ``relative_l2`` is magnitude-aware feature
    distillation on the pre-normalization pooled embedding; for unchanged norms
    ||s-t||^2/||t||^2 = 2(1-cos), so weight lambda/2 matches CADRE's directional
    penalty and only adds a norm-change penalty.  ``relational`` distils the
    teacher's anchor-anchor similarity distribution (temperature 0.02, the
    source-loss temperature) and constrains relative geometry, not positions.
    """
    if kind == "cosine":
        student = model(input_ids, attention_mask)
        with torch.no_grad():
            frozen = teacher(input_ids, attention_mask)
        return (1 - F.cosine_similarity(student, frozen, dim=-1)).mean()
    if kind == "relative_l2":
        student = pooled_unnormalized(model, input_ids, attention_mask).float()
        with torch.no_grad():
            frozen = pooled_unnormalized(teacher, input_ids, attention_mask).float()
        return (
            (student - frozen).pow(2).sum(dim=-1) / frozen.pow(2).sum(dim=-1).clamp_min(1e-12)
        ).mean()
    if kind == "relational":
        student = model(input_ids, attention_mask).float()
        with torch.no_grad():
            frozen = teacher(input_ids, attention_mask).float()
        if student.shape[0] < 2:
            raise ValueError("relational retention requires at least two anchors")
        diagonal = torch.eye(student.shape[0], device=student.device, dtype=torch.bool)
        student_logits = (student @ student.T / 0.02).masked_fill(diagonal, float("-inf"))
        frozen_logits = (frozen @ frozen.T / 0.02).masked_fill(diagonal, float("-inf"))
        frozen_prob = frozen_logits.softmax(dim=-1)
        student_logp = student_logits.log_softmax(dim=-1)
        frozen_logp = frozen_logits.log_softmax(dim=-1)
        # Off-diagonal KL(teacher || student); masked entries contribute zero.
        terms = frozen_prob * (frozen_logp - student_logp)
        return terms.masked_fill(diagonal, 0.0).sum(dim=-1).mean()
    raise ValueError(f"unknown retention loss: {kind}")


def partition_preservation_roles(
    texts: list[str], preserve_roles: str,
) -> list[tuple[bool, list[str]]]:
    """Assign a fixed auxiliary-example budget to encoder roles.

    ``False`` is the document function and ``True`` is the query function.
    The both-role arm splits, rather than duplicates, the anchor minibatch so
    all three arms consume the same number of auxiliary examples per step.
    """
    if preserve_roles == "document":
        return [(False, texts)]
    if preserve_roles == "query":
        return [(True, texts)]
    if preserve_roles == "both_full":
        # Each role keeps the full auxiliary budget (and, in the caller, the
        # full weight): an additional query budget, not a split of one.
        return [(False, texts), (True, texts)]
    if preserve_roles == "both":
        if len(texts) < 2:
            raise ValueError("both-role preservation requires at least two anchors")
        midpoint = len(texts) // 2
        return [(False, texts[:midpoint]), (True, texts[midpoint:])]
    raise ValueError(f"unknown preservation role: {preserve_roles}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", default="data/fiqa_train_hardneg_ids.json")
    ap.add_argument("--source", choices=sorted(SOURCE_SPECS), default="fiqa")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--stop_after_epoch", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preserve", type=float, default=0.0)
    ap.add_argument(
        "--preserve_roles",
        choices=("document", "query", "both", "both_full"),
        default="document",
    )
    ap.add_argument("--preserve_loss", choices=PRESERVE_LOSSES, default="cosine")
    ap.add_argument("--anchor_cap", type=int, default=1000)
    ap.add_argument(
        "--anchor_kind",
        choices=("miracl_target", "miracl_english", "miracl_all18", "flores_target", "flores_english"),
        default="miracl_target",
    )
    ap.add_argument("--l2sp", type=float, default=0.0)
    ap.add_argument("--lora", type=int, default=0)
    ap.add_argument("--freeze_layers", type=int, default=0)
    ap.add_argument("--mkd", type=float, default=0.0)
    ap.add_argument("--lancer", type=float, default=0.0)
    ap.add_argument("--concept_batch_size", type=int, default=256)
    ap.add_argument(
        "--combine_lora_retention", action="store_true",
        help="allow --lora together with --preserve (camera-ready composability test)",
    )
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.epochs <= 0 or args.batch_size <= 1 or args.lr <= 0:
        raise ValueError("epochs, batch_size, and lr must be positive")
    if args.stop_after_epoch < 0 or args.stop_after_epoch > args.epochs:
        raise ValueError("stop_after_epoch must be zero or at most epochs")
    if any(value < 0 for value in (
        args.preserve, args.l2sp, args.lora, args.freeze_layers, args.mkd,
        args.lancer,
    )):
        raise ValueError("method coefficients/ranks/layers must be non-negative")
    enabled = sum(bool(value) for value in (
        args.preserve, args.l2sp, args.lora, args.freeze_layers, args.mkd,
        args.lancer,
    ))
    combined = bool(args.combine_lora_retention and args.lora and args.preserve)
    if args.combine_lora_retention and not combined:
        raise ValueError("--combine_lora_retention requires both --lora and --preserve")
    if enabled > 1 and not (combined and enabled == 2):
        raise ValueError("run one comparator at a time; method combinations are not fair baselines")
    if args.preserve_roles != "document" and not args.preserve:
        raise ValueError("query/both preservation roles require --preserve")
    if args.preserve_loss != "cosine" and (
        not args.preserve or args.preserve_roles != "document"
    ):
        raise ValueError("non-cosine retention losses require --preserve and the document role")
    if args.preserve_roles == "both" and args.batch_size < 2:
        raise ValueError("both-role preservation requires batch_size >= 2")
    if args.lancer and args.concept_batch_size % 16:
        raise ValueError("--concept_batch_size must be divisible by 16 for LANCER")

    triple_path = Path(args.triples)
    spec = json.load(triple_path.open())
    assert spec["protocol"]["source_only"] is True
    if spec["protocol"].get("source", "fiqa") != args.source:
        raise ValueError(
            f"triples source {spec['protocol'].get('source')} != --source {args.source}"
        )
    source = SOURCE_SPECS[args.source]
    corpus_ds = load_dataset(
        source["corpus"], "corpus", split="corpus",
        revision=source["corpus_revision"],
    )
    query_ds = load_dataset(
        source["corpus"], "queries", split="queries",
        revision=source["corpus_revision"],
    )
    docs = {
        str(row["_id"]):
            (f"{str(row.get('title') or '').strip()} {str(row.get('text') or '').strip()}").strip()
        for row in corpus_ds
    }
    queries = {str(row["_id"]): str(row["text"]) for row in query_ds}
    triples = [
        (
            row["query_id"], row["positive_id"], row["negative_id"],
            queries[row["query_id"]], docs[row["positive_id"]], docs[row["negative_id"]],
        )
        for row in spec["triples"]
    ]
    # Build the false-negative mask from every judged training positive, not
    # merely the capped training triples. This is identical to the old FiQA
    # behavior and is essential for NF-Corpus, which has many positives/query.
    qrel_train = load_dataset(
        source["qrels"], split="train", revision=source["qrels_revision"],
    )
    relevant: dict[str, set[str]] = {}
    for row in qrel_train:
        if int(row["score"]) > 0:
            relevant.setdefault(str(row["query-id"]), set()).add(
                str(row["corpus-id"])
            )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    backbone = args.backbone or spec["protocol"]["miner"]
    model = DenseRetriever(backbone).to(args.device)
    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()
        if hasattr(model.encoder.config, "use_cache"):
            model.encoder.config.use_cache = False
    if args.freeze_layers:
        if args.freeze_layers > len(model.encoder.encoder.layer):
            raise ValueError("--freeze_layers exceeds the encoder depth")
        for parameter in model.encoder.embeddings.parameters():
            parameter.requires_grad_(False)
        for layer in model.encoder.encoder.layer[:args.freeze_layers]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
    if args.lora:
        from peft import LoraConfig, get_peft_model
        model.encoder = get_peft_model(model.encoder, LoraConfig(
            r=args.lora,
            lora_alpha=args.lora * 2,
            target_modules=["query", "value"],
            lora_dropout=0.05,
            bias="none",
        ))
    teacher = copy.deepcopy(model).eval() if args.preserve > 0 else None
    if teacher is not None:
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)

    anchors: list[str] = []
    anchor_languages = ""
    anchor_dataset_revision = None
    if teacher is not None:
        target_languages = ("sw", "te", "bn", "yo")
        if args.anchor_kind == "miracl_target":
            for lang in target_languages:
                anchors.extend(
                    text for _, text in load_miracl_corpus(lang, limit=3000) if text
                )
            anchor_languages = ",".join(target_languages)
            anchor_dataset_revision = DATASET_REVISIONS["miracl/miracl-corpus"]
        elif args.anchor_kind == "miracl_all18":
            all_languages = (
                "ar", "bn", "de", "en", "es", "fa", "fi", "fr", "hi",
                "id", "ja", "ko", "ru", "sw", "te", "th", "yo", "zh",
            )
            for lang in all_languages:
                anchors.extend(
                    text for _, text in load_miracl_corpus(lang, limit=3000) if text
                )
            anchor_languages = ",".join(all_languages)
            anchor_dataset_revision = DATASET_REVISIONS["miracl/miracl-corpus"]
        elif args.anchor_kind == "miracl_english":
            anchors.extend(
                text for _, text in load_miracl_corpus("en", limit=3000) if text
            )
            anchor_languages = "en"
            anchor_dataset_revision = DATASET_REVISIONS["miracl/miracl-corpus"]
        else:
            languages = target_languages if args.anchor_kind == "flores_target" else ("en",)
            anchor_flores = load_flores(list(languages))
            anchors.extend(
                text for language in languages for text in anchor_flores[language]
            )
            anchor_languages = ",".join(languages)
            anchor_dataset_revision = FLORES_REVISION
        random.Random(0).shuffle(anchors)
        anchors = anchors[:args.anchor_cap]
        if len(anchors) != args.anchor_cap:
            raise RuntimeError("incomplete unlabeled anchor pool")

    theta0 = (
        [parameter.detach().clone() for parameter in model.parameters()]
        if args.l2sp else None
    )
    mkd_flores = load_flores(["en", "sw", "te", "bn", "yo"]) if args.mkd else None
    lancer_languages = [
        "ar", "bn", "de", "en", "es", "fa", "fi", "fr",
        "hi", "id", "ja", "ko", "ru", "te", "th", "zh",
    ]
    lancer_flores = load_flores(lancer_languages) if args.lancer else None
    frozen_mkd_teacher = None
    if args.mkd:
        frozen_mkd_teacher = copy.deepcopy(model).eval()
        for parameter in frozen_mkd_teacher.parameters():
            parameter.requires_grad_(False)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=args.lr)
    steps_per_epoch = math.ceil(len(triples) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, round(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    rng_anchor = torch.Generator().manual_seed(args.seed)
    global_step = 0
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(triples)))
        random.Random(args.seed + epoch - 1).shuffle(order)
        model.train()
        for start in range(0, len(order), args.batch_size):
            rows = [triples[index] for index in order[start:start + args.batch_size]]
            qids, positive_ids, negative_ids, qs, ps, ns = zip(*rows, strict=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=args.device.startswith("cuda")):
                q = model(*tok(model, list(qs), True, args.device))
                p = model(*tok(model, list(ps), False, args.device))
                n = model(*tok(model, list(ns), False, args.device))
                logits = q @ torch.cat((p, n), dim=0).T / 0.02
                candidate_ids = list(positive_ids) + list(negative_ids)
                positive_mask = torch.tensor(
                    [[docid in relevant[qid] for docid in candidate_ids] for qid in qids],
                    device=args.device, dtype=torch.bool,
                )
                if not positive_mask.any(dim=1).all():
                    raise RuntimeError("a training row has no positive candidate")
                positive_logits = logits.masked_fill(~positive_mask, float("-inf"))
                loss = -(torch.logsumexp(positive_logits, dim=1) - torch.logsumexp(logits, dim=1)).mean()
                if teacher is not None:
                    ids = torch.randint(0, len(anchors), (len(rows),), generator=rng_anchor).tolist()
                    texts = [anchors[index] for index in ids]
                    role_losses = []
                    for is_query, role_texts in partition_preservation_roles(
                        texts, args.preserve_roles,
                    ):
                        ii, am = tok(model, role_texts, is_query, args.device)
                        role_losses.append(
                            retention_loss(model, teacher, ii, am, args.preserve_loss)
                        )
                    aggregate = (
                        torch.stack(role_losses).sum()
                        if args.preserve_roles == "both_full"
                        else torch.stack(role_losses).mean()
                    )
                    loss = loss + args.preserve * aggregate
                if theta0 is not None:
                    # L2-SP (Li et al., ICML 2018): regularize parameters to
                    # their pretrained starting point, not to zero.
                    penalty = sum(
                        ((parameter - initial) ** 2).sum()
                        for parameter, initial in zip(model.parameters(), theta0, strict=True)
                    )
                    loss = loss + args.l2sp * penalty
                if mkd_flores is not None:
                    # Multilingual KD (Reimers & Gurevych, EMNLP 2020): both
                    # English and its translation regress to the frozen
                    # teacher's English embedding. Parallel FLORES is auxiliary
                    # supervision and is recorded explicitly below.
                    count = max(4, len(rows) // 2)
                    indices = torch.randint(
                        0, len(mkd_flores["en"]), (count,), generator=rng_anchor,
                    ).tolist()
                    target_languages = ("sw", "te", "bn", "yo")
                    sampled_languages = [
                        target_languages[
                            int(torch.randint(0, len(target_languages), (1,), generator=rng_anchor))
                        ]
                        for _ in indices
                    ]
                    english = [mkd_flores["en"][index] for index in indices]
                    translated = [
                        mkd_flores[language][index]
                        for language, index in zip(sampled_languages, indices, strict=True)
                    ]
                    en_ids, en_mask = tok(model, english, False, args.device)
                    xx_ids, xx_mask = tok(model, translated, False, args.device)
                    with torch.no_grad():
                        target_embedding = frozen_mkd_teacher(en_ids, en_mask)
                    kd_loss = (
                        F.mse_loss(model(en_ids, en_mask), target_embedding)
                        + F.mse_loss(model(xx_ids, xx_mask), target_embedding)
                    )
                    loss = loss + args.mkd * kd_loss
                if lancer_flores is not None:
                    # Formula-faithful LANCER objective from the authors'
                    # release: mean absolute standardized feature/language
                    # correlation. FLORES is a controlled, public substitute
                    # for their 3M-per-language mC4 pool; rows are sampled
                    # independently so parallel structure is never used.
                    per_language = args.concept_batch_size // len(lancer_languages)
                    concept_texts: list[str] = []
                    for language in lancer_languages:
                        indices = torch.randint(
                            0, len(lancer_flores[language]), (per_language,),
                            generator=rng_anchor,
                        ).tolist()
                        concept_texts.extend(
                            lancer_flores[language][index] for index in indices
                        )
                    language_labels = torch.arange(
                        len(lancer_languages), device=args.device,
                    ).repeat_interleave(per_language)
                    concept_features = model(
                        *tok(model, concept_texts, False, args.device)
                    ).float()
                    loss = loss + args.lancer * language_correlation_loss(
                        concept_features, language_labels, len(lancer_languages)
                    )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step % 100 == 0:
                print(f"epoch={epoch} step={global_step}/{total_steps} loss={loss.item():.5f}", flush=True)

        path = out_prefix.with_name(f"{out_prefix.name}_epoch{epoch}.pt")
        encoder = (
            copy.deepcopy(model.encoder).cpu().merge_and_unload()
            if args.lora else model.encoder
        )
        preservation_method = {
            "miracl_target": "MRtgt",
            "miracl_english": "MRen",
            "miracl_all18": "MRall18",
            "flores_target": "FLtgt",
            "flores_english": "FLen",
        }[args.anchor_kind]
        if args.preserve and args.preserve_roles != "document":
            preservation_method = f"{preservation_method}-{args.preserve_roles}"
        if args.preserve and args.preserve_loss != "cosine":
            preservation_method = f"{preservation_method}-{args.preserve_loss}"
        method = (
            f"LoRA+{preservation_method}" if combined else
            preservation_method if args.preserve else
            "L2-SP" if args.l2sp else
            "LoRA" if args.lora else
            "partial-freeze" if args.freeze_layers else
            "multilingual-KD" if args.mkd else
            "LANCER" if args.lancer else
            "full-finetune"
        )
        payload = {
            "encoder": encoder.state_dict(),
            "metadata": model.metadata(),
            "training": {
                "source": args.source, "source_only_selection": True,
                "multilingual_metrics_seen": False,
                "corpus_revision": source["corpus_revision"],
                "qrels_revision": source["qrels_revision"],
                "triples_file_sha256": file_sha256(triple_path),
                "triples_payload_sha256": spec["triples_sha256"],
                "n_triples": len(triples), "hard_negative_miner": spec["protocol"]["miner"],
                "lr": args.lr, "epoch": epoch, "epochs_requested": args.epochs,
                "stop_after_epoch": args.stop_after_epoch,
                "steps_completed": global_step, "steps_per_epoch": steps_per_epoch,
                "scheduler_steps_planned": total_steps,
                "batch_size": args.batch_size, "seed": args.seed,
                "temperature": 0.02, "loss": "multi-positive InfoNCE",
                "in_batch_false_negatives_masked": True, "warmup_fraction": 0.1,
                "scheduler": "linear", "preserve": args.preserve,
                "preserve_mode": (
                    (
                        f"{args.preserve_roles} feature"
                        if args.preserve_loss == "cosine"
                        else f"{args.preserve_roles} {args.preserve_loss}"
                    )
                    if teacher is not None else "none"
                ),
                "preserve_loss": args.preserve_loss if teacher is not None else "none",
                "preserve_roles": args.preserve_roles if teacher is not None else "none",
                "anchor_kind": args.anchor_kind if teacher is not None else "none",
                "anchor_langs": anchor_languages if teacher is not None else "",
                "anchor_cap": len(anchors),
                "anchor_dataset_revision": (
                    anchor_dataset_revision if teacher is not None else None
                ),
                "method": method,
                "l2sp": args.l2sp,
                "lora_rank": args.lora,
                "lora_alpha": args.lora * 2 if args.lora else 0,
                "lora_target_modules": ["query", "value"] if args.lora else [],
                "lora_dropout": 0.05 if args.lora else 0.0,
                "freeze_layers": args.freeze_layers,
                "mkd": args.mkd,
                "mkd_languages": "en,sw,te,bn,yo" if args.mkd else "",
                "lancer": args.lancer,
                "lancer_languages": lancer_languages if args.lancer else [],
                "lancer_concept_batch_size": args.concept_batch_size if args.lancer else 0,
                "flores_revision": (
                    FLORES_REVISION
                    if args.mkd or args.lancer or args.anchor_kind.startswith("flores")
                    else None
                ),
                "gradient_checkpointing": args.gradient_checkpointing,
                "combine_lora_retention": combined,
                "upstream_fidelity": (
                    "formula-faithful public-corpus adaptation; FLORES replaces mC4"
                    if args.lancer else
                    "objective-level reproduction"
                    if args.l2sp or args.mkd else
                    "PEFT implementation of original LoRA parameterization"
                    if args.lora else
                    "native protocol"
                ),
            },
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        print(f"saved -> {path}", flush=True)
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            print(
                f"stopped after epoch {epoch} with the {args.epochs}-epoch "
                "scheduler horizon preserved",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
