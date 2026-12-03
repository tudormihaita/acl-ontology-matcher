# Project summary: contrastive bi-encoder for unsupervised ontology matching

Reference notes for presenting the project (RR2). Numbers come from `results/summary.csv`,
`results/final_config.md` and `results/error_analysis.json`.

## 1. The task in one sentence

Given two disease ontologies, **OMIM** (9,648 classes) and **ORDO** (9,275 classes), find which
classes mean the same disease, **without using any of the 3,721 known correct pairs for training**.
The known pairs are only used to *measure* how well the method does.

## 2. The idea

From RR1:
- **DeepAlignment** matches by *distance between vectors*: cheap and unsupervised, but imprecise
  (static word vectors).
- **BERTMap** learns from *pairs mined from the ontologies themselves*, but uses a **cross-encoder**
  that reads two names *together*. It must do that for every candidate pair, so it needs a candidate
  index plus rule-based extension and logical repair.

**This project combines both:** BERTMap's self-mined pairs, but a **bi-encoder** that turns *each
name on its own* into a vector. After training, every class is a point in one shared space, and
matching is "find the nearest point in the other ontology", as in DeepAlignment.

**Research question:** how far does nearest-neighbor search in such a learned space get, without
candidate selection, extension or repair?

## 3. The implementation (pipeline)

```
OWL files → parse → mine pairs → safe batches → train (InfoNCE) → embed all names → score class pairs → select matches → evaluate
```

### Step 1: Parsing (`ontology.py`)
For each class: its **names** (label + synonyms), **definitions** and **hierarchy** (parents,
children). Data decisions taken after inspecting the files:
- ORDO's synonyms are in `efo:alternative_term`, so they are read.
- ORDO's real disease hierarchy is in `part_of` links, so those are used; parents with more than
  200 children (like "disease") are ignored as too generic.
- OMIM's `skos:exactMatch` strings are **not** read: unclear origin, possible leakage.
- A Bio-ML preprocessing bug in OMIM ("iia" instead of "type" in 956 names) is repaired.

### Step 2: Mining training pairs (`pairs.py`)
Done **separately inside each ontology**, so the model never sees which OMIM class goes with which
ORDO class.
- **Positive pair:** two names of the same class, e.g. "prune belly syndrome" ↔ "pbs" (close).
- **Hard negative:** a name of a *sibling* class, e.g. "alzheimer disease 2" vs "alzheimer disease 3"
  (look alike, must be far apart). The **filtered** variant drops a sibling if the untrained model
  already finds it nearly identical (cosine > 0.85), since it may be a duplicate rather than a
  different disease.
- **Optional internal lexicon** (`lexicon.py`): extra names from abbreviations found in the text
  ("x-linked lissencephaly with abnormal genitalia (XLAG)"), rewrite rules learned from existing
  synonyms ("familial ↔ hereditary", seen 53 times), roman ↔ arabic numerals, spelling, and comma
  inversion ("deafness, autosomal recessive 17" → "autosomal recessive deafness 17").

### Step 3: Safe batches (`batching.py`)
During training every item in a batch counts as a *wrong answer* for every other anchor, so a batch
must not contain anything that is secretly correct. Four rules, enforced by tests:
1. one row per class (otherwise a class's own synonyms become "wrong" for each other);
2. one ontology per batch (otherwise an OMIM class and its true ORDO match could meet as "wrong");
3. no hard negative taken from another anchor's class;
4. no repeated text.

### Step 4: Training with InfoNCE (`train.py`)
Model: **MiniLM** (`all-MiniLM-L6-v2`, 22M parameters, a small pre-trained sentence encoder).

```
L = −log [ exp(cos(anchor, its positive)/τ) / Σ over all candidates in the batch exp(cos(anchor, candidate)/τ) ]
```

In a batch of 128 rows, each anchor sees its true positive plus about 255 wrong candidates (all
other positives and all hard negatives) and is trained to **pick the right one**: a 256-way
multiple-choice question. **τ (temperature)** sets how sharply near-misses are punished. One epoch =
338 steps, about **160 s** on an Apple M4 GPU.

### Step 5: Matching (`represent.py`, `match.py`)
1. **Embed every name once:** 37,671 names in about 10 s.
2. **Score each OMIM × ORDO class pair:** the *highest cosine over all their name pairs*.
3. **CSLS** re-scoring (below).
4. **Selection:**
   - `argmax`: each OMIM class takes its best ORDO class;
   - `mutual`: keep (s, t) only if t is s's best match **and** s is t's best match;
   - `stable marriage`: a one-to-one assignment.
5. **Threshold θ:** keep a pair if its score ≥ θ; θ is chosen on the validation split.

### What CSLS is
Some classes are **hubs**: generic names close to *everything* (e.g. "intellectual disability").
Plain cosine makes many sources pick the same hub, producing false positives. CSLS (Cross-domain
Similarity Local Scaling, from word translation) corrects this:

```
CSLS(s, t) = 2·cos(s, t) − r(s) − r(t)
```

r(x) = x's **average cosine to its 10 nearest neighbors** on the other side. A hub has a high r(t),
so its scores are penalized; a class in a sparse region has a low r, so a strong match to it stands
out. Intuition: "is t *unusually* close to s, compared with how close each is to everything else?"

Example (unit test): two sources both prefer target 0 by cosine (0.90 and 0.85); target 0 is a hub.
After CSLS, source 1 switches to target 1 (cosine 0.84), its real match.

## 4. Evaluation

**Split** (Bio-ML, the official benchmark):
- **Validation:** 1,116 known pairs. Only used to choose θ and each experiment's winner; never trained on.
- **Test:** 2,605 known pairs. Only used for reporting; it never influences a decision.

**Metrics:**

| Metric | Question | How |
|---|---|---|
| **Precision** | Of the predicted pairs, how many are correct? | correct predictions / all predictions |
| **Recall** | Of the true pairs, how many were found? | correct predictions / all true pairs |
| **F1** | One number balancing both (**main metric**) | harmonic mean of P and R |
| **Local MRR, Hits@k** | Is the correct target ranked high among 100 given candidates? | MRR = mean of 1/rank; Hits@1 = how often it ranks first |
| **Full R@1 / MRR** | Same, against **all** 8,838 ORDO classes | harder, global ranking |
| **Alignment** | Are true pairs close in the space? | mean squared distance of matched pairs; lower is better |

- When scoring test, predictions equal to a *validation* pair are ignored (and vice versa).
- **95% confidence intervals** come from bootstrapping (1,000 resamples).

## 5. Experiments

Each step changes **one** setting; the winner on **validation** F1 becomes the default for the next.

| ID | Question | Options (validation F1) | Winner |
|---|---|---|---|
| **B** | Baseline: identical-name matching | — | test F1 0.567 |
| **E0** | Baseline: MiniLM *without* training | — | test F1 0.615 (0.672 with the final matching rule) |
| **E1** | Which positives? | synonyms 0.631 · synonyms + lexicon 0.631 | **synonyms** (tie broken by MRR) |
| **E2** | Which hard negatives? | none 0.631 · siblings 0.626 · **filtered siblings 0.633** · parents/children 0.622 | **filtered siblings** |
| **E3a** | Which temperature τ? | 0.02: 0.625 · **0.05: 0.633** · 0.1: 0.623 | **τ = 0.05** |
| **E4** | Class score: best name pair or average? | **max 0.633** · mean 0.427 | **max** |
| **E5** | Scoring × selection | cosine or CSLS × argmax / mutual / stable marriage | **CSLS + mutual, 0.671** |
| **E5b** | Add parent similarity? | **λ = 0: 0.671** · λ = 0.1–0.3: 0.665 → 0.639 | **no** |
| **S** | Stable across seeds? | final config, seeds 42 / 43 / 44 | F1 0.726 ± 0.007 |
| *check* | Lexicon on the final config (decided in advance) | final 0.6709 · final + lexicon 0.6685 | final stays |

- E1–E3a train new models (about 3 min each); E4–E5b only change matching and reuse a trained model.
- E3a: τ = 0.02 had the best *test* F1 (0.685) but lost on validation, so it was not chosen.
  Choosing by test score would be cheating.

## 6. Final results (test split)

| | Precision | Recall | F1 |
|---|---|---|---|
| Identical-name matching | 0.891 | 0.415 | 0.567 |
| Untrained MiniLM, same matching | 0.688 | 0.656 | 0.672 |
| **Final model** | **0.845** | **0.636** | **0.726 ± 0.007** |

Final configuration: synonym positives, filtered-sibling negatives, τ = 0.05, max over name pairs,
CSLS + mutual nearest neighbors.

## 7. Conclusions

1. **The idea works.** Training only on pairs mined inside each ontology gives a space where
   nearest-neighbor search matches the ontologies well: F1 0.726 vs 0.567 for string matching, with
   no candidate index, extension or repair, in minutes on a laptop.
2. **Training improves precision, not ranking.** The untrained MiniLM already ranks the right class
   first about 3 times in 4 (full MRR 0.805 → 0.811 after training). Training changes
   **calibration**: true matches score *clearly* above wrong ones, so one threshold separates them.
   False positives drop from 774 to 340 while misses stay the same (896 → 900).
3. **The matching rule matters as much as training.** CSLS + mutual adds about +0.04 F1, echoing
   DeepAlignment from RR1: *distances alone are not alignments*.
4. **What did not help:** the lexicon, parent/child negatives, parent similarity at matching time,
   averaging names. Several differences (about 0.01) are within the noise.
5. **Precision is underestimated.** 73% of the "false positives" are OMIM classes with *no* known
   pair at all, and some are clearly right ("nanophthalmos → nanophthalmos / nanophthalmia"); the
   references are incomplete.
6. **The real errors are structural:** predicting the **parent or a sibling** of the right class
   ("lissencephaly 1 → classic lissencephaly" instead of "lissencephaly due to LIS1 mutation").
   This supports RR1's conclusion: *learned similarity finds the candidates; the ontology's structure
   and logic are needed to keep them correct*. Next steps: repair and extension (left out on purpose
   to answer the research question cleanly), self-training, a biomedical encoder, a second dataset.

**Why the lexicon failed:** MiniLM already handles small name variations when ranking, and the extra
variants slightly *lower* the similarity of near-identical matches (0.949 → 0.929), pushing some
correct pairs just below the threshold.
