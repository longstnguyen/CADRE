"""WiSE-FT baseline: interpolate base and fine-tuned encoder weights.

theta = (1-alpha) * base + alpha * finetuned. A strong, training-free
anti-forgetting baseline (Wortsman et al. 2022). Produces checkpoints to eval.
"""

import os
import sys
from pathlib import Path

import torch

from cadre.model import DenseRetriever


def interpolate_state_dict(
    base_sd: dict, ft_sd: dict, finetuned_weight: float
) -> dict:
    """WiSE-FT interpolation without corrupting non-floating buffers."""
    if set(base_sd) != set(ft_sd):
        missing = sorted(set(base_sd) - set(ft_sd))
        extra = sorted(set(ft_sd) - set(base_sd))
        raise ValueError(f"incompatible checkpoints: missing={missing}, extra={extra}")
    a = finetuned_weight
    # Interpolate trainable floating-point state. Integer/bool buffers encode
    # counters or masks and must not be silently cast to float.
    return {
        k: ((1 - a) * base_sd[k] + a * ft_sd[k]
            if torch.is_floating_point(base_sd[k])
            else ft_sd[k].clone())
        for k in base_sd
    }


def main() -> None:
    # usage: clir_wiseft.py <ft_checkpoint> <tag> alpha1 alpha2 ...
    ft_path = (sys.argv[1] if len(sys.argv) > 1
               else "artifacts/clir/ft_nopreserve.pt")
    tag = sys.argv[2] if len(sys.argv) > 2 else "wise"
    alphas = [float(a) for a in sys.argv[3:]] or [0.3, 0.5, 0.7]

    base = DenseRetriever("intfloat/multilingual-e5-base")
    base_sd = base.encoder.state_dict()
    payload = torch.load(ft_path, map_location="cpu", weights_only=False)
    base.validate_checkpoint(payload)
    ft_sd = payload["encoder"]

    for a in alphas:
        mixed = interpolate_state_dict(base_sd, ft_sd, a)
        out = Path(f"artifacts/clir/ft_{tag}{a}.pt")
        out.parent.mkdir(parents=True, exist_ok=True)
        mixed_payload = {
            "encoder": mixed,
            "metadata": base.metadata(),
            "method": {
                "name": "WiSE-FT",
                "alpha_finetuned": a,
                "alpha_base": 1 - a,
                "source_checkpoint": ft_path,
                "source_training": payload.get("training"),
            },
        }
        tmp = out.with_suffix(out.suffix + ".tmp")
        torch.save(mixed_payload, tmp)
        os.replace(tmp, out)
        print(f"alpha_finetuned={a} -> {out}")


if __name__ == "__main__":
    main()
