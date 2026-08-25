"""Evaluate one checkpoint on complete MIRACL or Mr.TyDi native pools."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from cadre import DenseRetriever
from cadre.eval import evaluate_language
from cadre.provenance import checkpoint_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("miracl", "mrtydi"), default="miracl")
    parser.add_argument("--languages", default="sw,te,bn,yo")
    parser.add_argument("--backbone", default="intfloat/multilingual-e5-base")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--topk", type=int, default=100)
    args = parser.parse_args()

    languages = [language.strip() for language in args.languages.split(",") if language.strip()]
    if not languages:
        raise ValueError("--languages must contain at least one language")

    model = DenseRetriever(args.backbone)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.validate_checkpoint(state)
        state = state["encoder"] if isinstance(state, dict) and "encoder" in state else state
        model.encoder.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    identity_target = args.checkpoint or args.backbone
    checkpoint = checkpoint_identity(identity_target, args.backbone, model.metadata())

    previous_benchmark = os.environ.get("CLIR_BENCH")
    os.environ["CLIR_BENCH"] = args.benchmark
    try:
        results = [
            evaluate_language(model, language, args.device, topk=args.topk)
            for language in languages
        ]
    finally:
        if previous_benchmark is None:
            os.environ.pop("CLIR_BENCH", None)
        else:
            os.environ["CLIR_BENCH"] = previous_benchmark

    payload = {
        "protocol": {
            "benchmark": args.benchmark,
            "languages": languages,
            "backbone": args.backbone,
            "checkpoint": checkpoint,
            "retrieval": "exact global dot-product top-k over the complete native pool",
        },
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(out)


if __name__ == "__main__":
    main()
