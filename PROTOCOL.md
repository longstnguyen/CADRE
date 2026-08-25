# Locked experimental protocol

## Scope and evidence tiers

The paper distinguishes three evidence tiers rather than pooling them into one matrix:

1. **Confirmatory FiQA panel.** English FiQA adaptation with multilingual E5-base, three paired seeds, a frozen source-selection rule, and a joint functional-forgetting gate.
2. **Precommitted source-domain replication.** The same intervention on English NF-Corpus, used to test whether the FiQA pattern survives a source-domain change.
3. **Bounded post-target diagnostics.** Role, anchor-budget/source, backbone, sparse, Qwen, and late-interaction studies that characterize mechanism and boundaries. These are reported as diagnostics, not retroactively promoted to confirmatory evidence.

## Confirmatory contract

- Backbone: `intfloat/multilingual-e5-base` at revision `d128750597153bb5987e10b1c3493a34e5a4502a`.
- Source training set: all 14,166 judged-positive FiQA pairs, each paired with one non-relevant passage mined by the frozen backbone.
- Optimizer: AdamW, learning rate `1e-6`, batch size 32, maximum length 192, 10% linear warmup, temperature 0.02.
- Seeds: 0, 1, 2. Epoch 1 is the matched confirmatory endpoint. Epochs 2--4 for seed 0 form a trajectory diagnostic and are not used to replace the locked endpoint.
- Source selection and acceptance use only FiQA validation. Source test is opened after selection.
- Primary target slices: MIRACL `sw/te/bn/yo`, Mr.TyDi `sw/te/bn`, and LAReQA's eleven-language shared pool.
- Primary native-pool metric: nDCG@10. Mr.TyDi also reports its official MRR@100 and Recall@100. LAReQA reports mAP in the shared answer pool plus same-language and cross-language-only decompositions.
- Target queries, relevance judgments, and retrieval scores are never training inputs and never select checkpoints.

The triple payload SHA-256, dataset/model revisions, and remaining constants are machine-readable in `configs/fiqa_paper_lock.json`.

## Functional-forgetting gate

A target decline is called functional forgetting only when paired uncertainty intervals support both parts of the event:

1. the adapted checkpoint improves held-out source retrieval over the pretrained checkpoint; and
2. the same paired intervention decreases the specified target slice.

Target damage without a supported source gain is reported as degradation, not functional forgetting. The paper keeps each candidate-pool axis separate; it does not average native-pool MIRACL/Mr.TyDi scores with LAReQA's shared multilingual pool.

## CADRE intervention

CADRE uses the same English triples, optimizer, learning rate, epochs, batches, and seeds as full fine-tuning. At each update, a batch of unlabeled anchor passages is encoded by the student and a frozen copy of the pretrained encoder in the document role. The mean cosine distance is added with weight 8.

The 1,000-anchor pool is sampled once with seed 0 from MIRACL passages in `sw`, `te`, `bn`, and `yo`; it contains no query, label, or target metric. The coefficient 8 was selected during exploratory pilot work and frozen before the clean confirmatory reruns. No confirmatory target result was used to retune or reselect it. This provenance matters: the release does not describe the coefficient as source-only selected or target-blind from project inception.

The internal artifact key `mrtgt` predates the final method name and maps exactly to CADRE. Hashes and raw keys remain unchanged so the audit trail is not rewritten after the fact.

## Comparator accounting

Full fine-tuning, CADRE, WiSE-FT, L2-SP, LoRA-64, and partial freezing use the same labeled English source data. Multilingual KD and LANCER additionally use parallel multilingual auxiliary data and are therefore shown with explicit auxiliary-data disclosure. Published-method ports and architecture changes follow their upstream scoring function where available, including pooling, query/document prefixes, normalization, and model revisions.

## Artifact boundaries

This repository includes compact aggregate outputs sufficient to audit every displayed paper value. It intentionally excludes model weights, Hugging Face caches, downloaded benchmark corpora, raw per-query score files, job controllers, and cluster logs. Those omitted files are large, machine-specific, or potentially identifying; all can be regenerated from the public resources and frozen revisions in the code.
