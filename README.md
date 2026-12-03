# acl-ontology-matcher

**Contrastive bi-encoder for unsupervised ontology matching.** A small sentence encoder is trained
with an InfoNCE objective on positive/negative label pairs mined *inside* each ontology (no
reference mappings), and two ontologies are then matched by nearest-neighbor search in the shared
embedding space. It combines BERTMap's self-mined training pairs with DeepAlignment's matching in a
vector space. ACL course project, research report 2 (RR2).

On Bio-ML **OMIM → ORDO** (equivalence, unsupervised setting) the final model reaches
**test F1 0.726 ± 0.007** (3 seeds), against 0.567 for exact string matching and 0.672 for the
pre-trained encoder with the same matching.

- [Method](#method) · [Setup](#setup) · [Quick check](#quick-check-smoke-run) ·
  [Reproduce the experiments](#reproduce-the-experiments) · [Demo](#demo) · [Results](#results) ·
  [Repository layout](#repository-layout) · [Notes and limitations](#notes-and-limitations)
- Full specification and every design decision: [`docs/SPEC.md`](docs/SPEC.md).
  Results notebook: [`notebooks/results.ipynb`](notebooks/results.ipynb).

## Method

```mermaid
flowchart LR
    subgraph PO["Per ontology (OMIM, ORDO), no mappings"]
        O["OWL file"] --> P["parse: labels,<br/>synonyms, hierarchy"]
        P --> M["mine pairs:<br/>synonym positives,<br/>sibling negatives"]
        P -.-> L["internal lexicon<br/>(ablation)"]
        L -.-> M
    end
    M --> B["batches: one row per class,<br/>one ontology per batch,<br/>no false negatives"]
    B --> T["InfoNCE training<br/>MiniLM bi-encoder"]
    T --> E["embed every label once"]
    E --> S["class scores: max cosine<br/>over label pairs, CSLS"]
    S --> X["mutual nearest neighbors<br/>+ threshold θ from validation"]
    X --> R["mappings.tsv"]
```

1. **Parsing** (`ontology.py`). Named classes with their labels (`rdfs:label`, exact synonyms, ORDO's
   `efo:alternative_term`), definitions and hierarchy (`rdfs:subClassOf` plus ORDO's `part_of`
   classification). Cross-reference properties are never read.
2. **Pair mining** (`pairs.py`, `lexicon.py`). Positive pair = two names of the same class. Hard
   negative = a name of a sibling class (filtered: siblings that are near-duplicates are dropped).
   An internal lexicon (abbreviations, rewrite rules mined from synonym pairs, numerals, spelling,
   comma inversion) can add name variants as extra positives.
3. **Batching** (`batching.py`). InfoNCE treats every other item in a batch as a negative, so batches
   never contain anything that is secretly a positive: one row per class, one ontology per batch, no
   hard negative from another anchor's class, no repeated anchor/positive text. Enforced by tests.
4. **Training** (`train.py`). InfoNCE (scaled cosine, softmax over all positives and hard negatives of
   the batch) on `sentence-transformers/all-MiniLM-L6-v2`, τ = 0.05, batch 128, one epoch.
5. **Matching** (`represent.py`, `match.py`). Every label is embedded once. A class pair scores the
   maximum cosine over its label pairs; CSLS removes "hub" targets; mutual nearest neighbors keeps
   (s, t) only if each is the other's best match; θ is chosen on the validation split.
6. **Evaluation** (`evaluate.py`, `pipeline.py`). Global P/R/F1 (the other split as null references),
   local ranking on the official candidate lists, full retrieval against all target classes,
   alignment/uniformity of the space, bootstrap confidence intervals.

**Protocol.** Reference mappings are never used for training. Every choice (θ, each experiment's
winner) is made on the validation split; the test split is only reported.

## Setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). On Apple silicon PyTorch uses the
MPS backend; CUDA and CPU also work (`device: auto` in the config).

```bash
git clone <this repository> acl-ontology-matcher && cd acl-ontology-matcher
uv sync --extra dev                    # creates .venv with all dependencies
export PYTORCH_ENABLE_MPS_FALLBACK=1   # Apple silicon only
uv run pytest -q                       # 150+ unit tests, a few seconds
```

### Data

```bash
bash scripts/download_data.sh          # Bio-ML OMIM-ORDO from Zenodo
uv run python -m contrastive_om.cli stats --config configs/base.yaml   # writes results/data_stats.json
```

The download goes to `data/raw/bio-ml/omim-ordo/`. [`data/README.md`](data/README.md)
documents the actual layout and four data decisions: Bio-ML's 30% `train.tsv` is used as the
**validation** split (never for training), OMIM's `skos:exactMatch` strings are not read, ORDO's
`part_of` hierarchy is used, and an OMIM preprocessing artifact ("iia" for "type") is repaired.

## Reproduce the experiments

Every experiment is one YAML file in `configs/` that inherits `configs/base.yaml` (and, along the
decision chain, the previous step's winner). One command runs mining, training, matching and
evaluation, writes `runs/<timestamp>-<name>/` and appends a row to `results/summary.csv`:

```bash
uv run python -m contrastive_om.cli run --config configs/<name>.yaml
```

| ID | Question | Config(s) |
|---|---|---|
| B | exact string matching | `string_match.yaml` |
| E0 | pre-trained encoder, no training | `pretrained.yaml` |
| E1 | do lexicon positives help? | `syn.yaml`, `syn_lex.yaml` |
| E2 | which hard negatives are useful? | `neg_sibling.yaml`, `neg_sibling_filtered.yaml`, `neg_hierarchy.yaml` |
| E3a | which temperature value is best? | `temp_0.02.yaml`, `temp_0.1.yaml` (0.05 = E2 winner) |
| E4, E5, E5b | max vs mean, cosine vs CSLS × argmax / mutual / stable marriage, neighbor re-scoring | `scripts/inference_ablations.py RUN_DIR` (no training) |
| final, S | chosen configuration, seeds 42 / 43 / 44 | `final.yaml` (`--set seed=43`) |

The whole sequence, in order, is in **`scripts/reproduce_all.sh`** (about 45 minutes on a Mac mini M4).
Other useful commands:

```bash
uv run python -m contrastive_om.cli mine --config configs/syn.yaml          # pair statistics only
uv run python -m contrastive_om.cli evaluate --run runs/<run> --set match.selection=mutual
uv run python -m contrastive_om.cli summary                                 # compare runs, winner on validation
uv run python -m contrastive_om.cli analyze                                 # error analysis + figures
```

Any config value can be overridden from the command line with `--set key=value`
(e.g. `--set pairs.positives='[syn, lex]'`).

### Results notebook

`notebooks/results.ipynb` only reads `results/`. Register the project's environment
as a Jupyter kernel once (installed inside `.venv`, nothing global changes), then open or execute it:

```bash
uv run python -m ipykernel install --sys-prefix --name acl-ontology-matcher --display-name "acl-ontology-matcher (.venv)"
uv run jupyter lab notebooks/results.ipynb
# or, headless:
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
```

## Demo

Match **any two OWL files** with a trained model (no references needed):

```bash
uv run python -m contrastive_om.cli match --config configs/final.yaml \
    --model runs/<final-run>/model \
    --source tests/fixtures/toy_a.owl --target tests/fixtures/toy_b.owl \
    --threshold 0.3 --out mappings.tsv
```

Nearest target classes for a free-text name:

```bash
uv run python -m contrastive_om.cli inspect --config configs/final.yaml \
    --model runs/<final-run>/model --query "cardiomyopathy, dilated, 1a"
```

## Results

Test split (2,605 mappings), θ chosen on validation. Final = mean ± std over 3 seeds.
Details: [`results/final_config.md`](results/final_config.md); every run: `results/summary.csv`.

| | Precision | Recall | F1 | Local MRR | Full R@1 |
|---|---|---|---|---|---|
| String match | 0.891 | 0.415 | 0.567 | 0.816 | 0.716 |
| Pre-trained MiniLM, cosine + argmax | 0.816 | 0.493 | 0.615 | 0.856 | 0.747 |
| Pre-trained MiniLM, CSLS + mutual | 0.688 | 0.656 | 0.672 | 0.869 | 0.759 |
| **Final (contrastive, CSLS + mutual)** | **0.845 ± 0.009** | **0.636 ± 0.016** | **0.726 ± 0.007** | **0.870** | **0.775** |

Final configuration: synonym positives, one filtered-sibling hard negative per row, InfoNCE with
τ = 0.05; matching with max over label pairs, CSLS and mutual nearest neighbors.

What the experiments show:

1. **Contrastive training mainly improves precision at a threshold, not ranking.** With identical
   matching it halves the false positives (774 → 340) at the same recall, while full-retrieval MRR
   moves only 0.805 → 0.811: the pre-trained encoder already ranks well.
2. **The matching step matters as much as training.** CSLS + mutual nearest neighbors adds about
   +0.04 F1 on top of the trained model.
3. **Not helpful here:** lexicon positives (neutral in two comparisons), parent/child negatives,
   neighbor re-scoring, mean class vectors. Differences of about 0.01 F1 are within the noise.
4. **Precision is a lower bound.** 73% of the final model's false positives come from OMIM classes that
   have no reference mapping at all, and several of them are correct equivalences.
5. **Remaining errors are mostly granularity confusions** (predicting the parent or a sibling of the
   correct class), the kind of error that structural repair, left out of this core, addresses.

![Ablation chain](results/figures/ablation_f1.png)

More: [`notebooks/results.ipynb`](notebooks/results.ipynb), [`results/error_examples.md`](results/error_examples.md),
[`results/lexicon_examples.md`](results/lexicon_examples.md), [`results/figures/`](results/figures/).

## Repository layout

```
configs/            base.yaml, smoke.yaml and one YAML per experiment
data/README.md      dataset layout and data decisions (data itself is downloaded, git-ignored)
docs/SPEC.md        full specification, decisions and protocol
notebooks/          results.ipynb (reads results/, runs in seconds)
results/            summary.csv, final_config.md, error/lexicon examples, figures/
scripts/            download_data.sh, inference_ablations.py, reproduce_all.sh
src/contrastive_om/
  ontology.py       OWL parsing, hierarchy, statistics
  lexicon.py        internal lexicon (abbreviations, rewrite rules, normalization table)
  pairs.py          positive / hard-negative mining, leakage check
  batching.py       batch construction under the InfoNCE batch rules
  train.py          InfoNCE training loop
  represent.py      label embeddings, max / mean class representations
  match.py          scoring, CSLS, selection, string-match baseline
  evaluate.py       metrics, threshold selection, bootstrap, summary.csv
  pipeline.py       run = mine -> train -> evaluate
  analysis.py       error categories, examples, figures
  cli.py            command-line interface
tests/              unit tests and toy OWL fixtures
runs/               per-run outputs (git-ignored)
```

## Notes and limitations

- **One task.** Results are for OMIM → ORDO only; OAEI Conference and other Bio-ML tasks are
  extensions (SPEC §10).
- **Small differences are noise.** Several ablation steps differ by less than 0.01 validation F1,
  inside the confidence intervals; the decision chain follows the protocol regardless.
- **Incomplete references.** Bio-ML's mappings do not cover every true equivalence, so predictions for
  unmapped classes count as false positives.
- **Encoder.** MiniLM is a general-domain model; a biomedical encoder (PubMedBERT, E6) was not run.
  SapBERT-style UMLS-trained encoders are excluded on purpose (they would leak the answer).

## References

- He, Chen, Antonyrajah, Horrocks. *BERTMap: A BERT-based ontology alignment system.* AAAI 2022.
- He et al. *Machine learning-friendly biomedical datasets for equivalence and subsumption ontology
  matching (Bio-ML).* ISWC 2022.
- Kolyvakis, Kalousis, Kiritsis. *DeepAlignment: Unsupervised ontology matching with refined word
  vectors.* NAACL 2018.
- van den Oord, Li, Vinyals. *Representation learning with contrastive predictive coding (InfoNCE).* 2018.
- Conneau, Lample, Ranzato, Denoyer, Jégou. *Word translation without parallel data (CSLS).* ICLR 2018.
- Wang, Isola. *Understanding contrastive representation learning through alignment and uniformity on
  the hypersphere.* ICML 2020.
- Schwartz, Hearst. *A simple algorithm for identifying abbreviation definitions in biomedical text.* PSB 2003.
- Reimers, Gurevych. *Sentence-BERT.* EMNLP 2019 (sentence-transformers).
