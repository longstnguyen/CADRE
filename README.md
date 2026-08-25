# CADRE: anonymous reproducibility artifact

This is the anonymous artifact for **English-Only Adaptation Splits Monolingual and Cross-Lingual Retrieval: Task-Axis Dissociation and Retention Trade-offs**.

It contains the exact dense-retrieval training and evaluation implementation, the locked experimental contract, compact audited results, and the anonymous paper source. Model checkpoints, benchmark caches, raw datasets, per-query outputs, and machine-specific launch files are deliberately omitted to keep the artifact small and free of identifying or operational data.

## What is CADRE?

CADRE (**C**osine-**A**nchored **D**ocument **RE**tention) adds one frozen-teacher term to an English source update. For unlabeled target-language passages `x`, it penalizes the cosine distance between the student's and pretrained model's document-role embeddings:

```text
L = L_source + lambda * mean_x(1 - cos(f_theta^d(x), f_theta0^d(x)))
```

The confirmatory configuration uses `lambda=8`, 1,000 unlabeled passages in Swahili, Telugu, Bengali, and Yoruba, and the document role. The original experiment files use the internal key `mrtgt`; throughout this release, `mrtgt` is an exact historical alias for CADRE, not a different method.

## Repository map

- `src/cadre/`: backbone-aware pooling, prefixes, frozen revisions, data loaders, exact blockwise retrieval, losses, and provenance checks.
- `scripts/`: source preparation/training/selection, source and multilingual evaluation, WiSE-FT construction, and statistical analyses.
- `configs/fiqa_paper_lock.json`: frozen headline contract and hashes.
- `data/fiqa_train_hardneg_ids.json`: the exact source-only ID triples used by the paper.
- `results/results_snapshot.json`: compact snapshot of 598 audited paper values and their provenance.
- `results/audited/`: headline paired/hierarchical analyses, drift analysis, and method-matrix summary.
- `paper/`: anonymous LaTeX source, generated tables/figures, bibliography, and the current compiled manuscript.
- `PROTOCOL.md`: evidence tiers, leakage controls, model selection, and method accounting.

## Install and smoke test

Python 3.10+ and a CUDA-capable PyTorch installation are recommended. The reported runs use mixed precision automatically (`bfloat16` when supported).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/check_release.py
```

The scripts download only public model and dataset releases. Exact Hugging Face revisions are pinned in `src/cadre/model.py`, `src/cadre/data.py`, `src/cadre/flores.py`, and `scripts/fiqa_prepare_source.py`.

## Reproduce the confirmatory FiQA comparison

The exact 14,166 source-only ID triples are included under `data/`. To regenerate them, mine one hard negative per query using the frozen E5-base retriever; the script records a content hash that `check_release.py` verifies.

```bash
python scripts/fiqa_prepare_source.py \
  --source fiqa \
  --out artifacts/confirmatory/fiqa_source/train_hardneg_ids.json
```

Then run matched full fine-tuning and CADRE. The trainer saves an epoch checkpoint after every pass; the paper reports epoch 1 for all three seeds and uses the longer seed-0 trajectory only as a bounded diagnostic.

```bash
for seed in 0 1 2; do
  python scripts/fiqa_train_source.py \
    --source fiqa \
    --triples data/fiqa_train_hardneg_ids.json \
    --out_prefix artifacts/confirmatory/fiqa_source/ft_fiqa_np_lr1e6_s${seed} \
    --lr 1e-6 --epochs 4 --seed "${seed}" --batch_size 32

  python scripts/fiqa_train_source.py \
    --source fiqa \
    --triples data/fiqa_train_hardneg_ids.json \
    --out_prefix artifacts/confirmatory/fiqa_source/ft_fiqa_cadre_lr1e6_s${seed} \
    --lr 1e-6 --epochs 4 --seed "${seed}" --batch_size 32 \
    --preserve 8 --preserve_roles document \
    --anchor_kind miracl_target --anchor_cap 1000
done
```

Evaluate source validation/test without touching a multilingual target:

```bash
python scripts/fiqa_eval_source.py CHECKPOINT OUT.json --source fiqa --split validation
python scripts/fiqa_eval_source.py CHECKPOINT OUT.json --source fiqa --split test
```

Evaluate the frozen checkpoint, full fine-tuning, or CADRE on a native candidate pool:

```bash
python scripts/eval_native.py --benchmark miracl --languages sw,te,bn,yo \
  --checkpoint CHECKPOINT --out OUT.json

python scripts/eval_native.py --benchmark mrtydi --languages sw,te,bn \
  --checkpoint CHECKPOINT --out OUT.json

python scripts/clir_eval_lareqa.py CHECKPOINT_OR_BACKBONE OUT.json
```

Omit `--checkpoint` in `eval_native.py` to evaluate the pinned pretrained backbone. For LAReQA, pass `intfloat/multilingual-e5-base` as `CHECKPOINT_OR_BACKBONE`.

## Comparator switches

The same trainer enforces one adaptation method per run. The matched comparator flags are:

```text
L2-SP:            --l2sp COEFFICIENT
LoRA-64:          --lora 64
partial freezing: --freeze_layers 10
multilingual KD:  --mkd COEFFICIENT
LANCER:           --lancer COEFFICIENT --concept_batch_size 256
```

WiSE-FT checkpoints are constructed from a full-fine-tuning checkpoint with `fiqa_make_wiseft.py` and selected only on the source validation split with `fiqa_select_wiseft.py`. Auxiliary-data methods are identified separately in the protocol because they do not share CADRE's unlabeled-anchor information budget.

## Rebuild the paper

The checked-in tables and figures are compact projections of the audited snapshot. From `paper/`:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

The artifact is released for review and reproducibility. It contains no author names, affiliations, local filesystem paths, server addresses, credentials, or Git history from the development repository.
