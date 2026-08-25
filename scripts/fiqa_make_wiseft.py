"""Create WiSE-FT checkpoints for the frozen FiQA full-FT trajectory.

The interpolation formula is taken verbatim from the authors' release.  This
script only creates weights; source validation and target evaluation remain in
the queue runner so the target sets cannot select alpha.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from cadre import DenseRetriever
from clir_wiseft import interpolate_state_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--out_dir", default="artifacts/confirmatory/fiqa_related")
    parser.add_argument("--tag", default="wise_s0")
    parser.add_argument("--backbone", default="intfloat/multilingual-e5-base")
    parser.add_argument("--source", default="fiqa")
    parser.add_argument("--selection_split", default="source validation only")
    parser.add_argument(
        "--alphas", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    )
    args = parser.parse_args()

    alphas = [float(value) for value in args.alphas.split(",")]
    if not alphas or any(not 0 < alpha < 1 for alpha in alphas):
        raise ValueError("WiSE-FT interior alphas must all be in (0, 1)")
    if len(set(alphas)) != len(alphas):
        raise ValueError("duplicate WiSE-FT alpha")

    base = DenseRetriever(args.backbone)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    base.validate_checkpoint(payload)
    if payload.get("metadata", {}).get("backbone") != args.backbone:
        raise ValueError("WiSE-FT source checkpoint/backbone mismatch")
    if payload.get("training", {}).get("method", "full-finetune") != "full-finetune":
        raise ValueError("WiSE-FT source must be the frozen full-finetune checkpoint")
    base_state = base.encoder.state_dict()
    finetuned_state = payload["encoder"]
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)

    manifest = {
        "method": "WiSE-FT",
        "selection_split": args.selection_split,
        "target_metrics_seen": False,
        "backbone": args.backbone,
        "source": args.source,
        "formula": "theta=(1-alpha)*theta_pretrained+alpha*theta_finetuned",
        "source_checkpoint": str(Path(args.checkpoint)),
        "alphas": alphas,
        "upstream_revision": "58b7a4b343b09dc06606aa929c2ef51accced8d1",
        "checkpoints": [],
    }
    for alpha in alphas:
        tag = f"a{round(alpha * 10):02d}"
        path = output / f"{args.tag}_{tag}.pt"
        mixed = interpolate_state_dict(base_state, finetuned_state, alpha)
        mixed_payload = {
            "encoder": mixed,
            "metadata": base.metadata(),
            "training": {
                "source": args.source,
                "source_only_selection": True,
                "multilingual_metrics_seen": False,
                "method": "WiSE-FT",
                "alpha_finetuned": alpha,
                "alpha_pretrained": 1 - alpha,
                "source_checkpoint": args.checkpoint,
                "source_training": payload.get("training"),
                "upstream_revision": manifest["upstream_revision"],
            },
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(mixed_payload, temporary)
        os.replace(temporary, path)
        manifest["checkpoints"].append({"alpha": alpha, "path": str(path)})
        print(f"alpha={alpha:.1f} -> {path}")

    path = output / f"{args.tag}_manifest.json"
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(manifest, handle, indent=2)
    os.replace(temporary, path)


if __name__ == "__main__":
    main()
