"""Phase 6 analysis (SPEC §7): error categories, examples, lexicon examples, UMAP and plots.

Everything is recomputed from saved runs (models and cached label embeddings); no training.
Predictions are reproduced with the run's matching settings and the θ chosen on validation.
Test references are used here only to *describe* errors, never to choose anything.
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from contrastive_om import evaluate as ev
from contrastive_om.config import load_config
from contrastive_om.match import match
from contrastive_om.ontology import Ontology
from contrastive_om.pipeline import _alignable_mask, _parent_indices, load_task_ontologies
from contrastive_om.represent import embed_ontology

log = logging.getLogger(__name__)

FINAL_MATCH = {"class_repr": "max", "scoring": "csls", "selection": "mutual", "neighbor_lambda": 0.0}
CHAIN_MATCH = {"class_repr": "max", "scoring": "cosine", "selection": "argmax", "neighbor_lambda": 0.0}

# Reference palette (dataviz skill, light mode), categorical slots in fixed order + chrome.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


# --------------------------------------------------------------------------- loading runs


def latest_run(summary_csv: str | Path, name: str, seed: int | None = None) -> Path:
    import pandas as pd

    d = pd.read_csv(summary_csv)
    d = d[d["name"] == name]
    if seed is not None:
        d = d[d["seed"] == seed]
    if d.empty:
        raise ValueError(f"no run named {name!r} (seed {seed}) in {summary_csv}")
    return Path(d.iloc[-1]["run"])


class RunPredictions:
    """A run's model, scores and θ-filtered predictions under given matching settings."""

    def __init__(self, run_dir: Path, match_settings: dict, onts: dict[str, Ontology]):
        from contrastive_om.train import load_encoder

        self.run_dir = Path(run_dir)
        self.cfg = load_config(self.run_dir / "config.yaml", overrides={"match": match_settings})
        model_dir = self.run_dir / "model"
        model = load_encoder(self.cfg, path=str(model_dir) if model_dir.exists() else None)
        src, tgt = onts["source"], onts["target"]
        self.src_emb = embed_ontology(src, model, self.run_dir / "cache", tag=f"src-{src.name}")
        self.tgt_emb = embed_ontology(tgt, model, self.run_dir / "cache", tag=f"tgt-{tgt.name}")
        result = match(self.src_emb, self.tgt_emb, _alignable_mask(src, self.src_emb), _alignable_mask(tgt, self.tgt_emb),
                       self.cfg.match, _parent_indices(src, self.src_emb), _parent_indices(tgt, self.tgt_emb))
        self.scores = result.scores
        metrics = json.loads((self.run_dir / f"eval-{self.cfg.hash('match')}" / "metrics.json").read_text())
        self.theta = metrics["theta"]
        self.metrics = metrics
        self.predictions = ev.apply_threshold(result.mappings, self.theta)
        self.src_index, self.tgt_index = self.src_emb.index, self.tgt_emb.index
        # the recomputed predictions must reproduce the run's saved test metrics exactly
        test = ev.read_mappings(self.cfg.task.test_refs)
        val = ev.read_mappings(self.cfg.task.val_refs)
        f1 = ev.global_matching(self.predictions, test, val).f1
        if abs(f1 - metrics["test_f1"]) > 1e-6:
            raise RuntimeError(f"{run_dir}: recomputed test F1 {f1:.6f} != saved {metrics['test_f1']:.6f}")

    def rank(self, s: str, t: str) -> int:
        row = self.scores[self.src_index[s]]
        gold = row[self.tgt_index[t]]
        return int((row >= gold).sum()) if np.isfinite(gold) else len(row)

    def score(self, s: str, t: str) -> float:
        return float(self.scores[self.src_index[s], self.tgt_index[t]])


# --------------------------------------------------------------------------- error categories

_WORD = re.compile(r"[a-z0-9]+")


def token_jaccard(a: list[str], b: list[str]) -> float:
    """Best token-Jaccard over label pairs of two classes."""
    best = 0.0
    for x in a:
        tx = set(_WORD.findall(x))
        for y in b:
            ty = set(_WORD.findall(y))
            if tx | ty:
                best = max(best, len(tx & ty) / len(tx | ty))
    return best


def _up(ont: Ontology, iri: str, hops: int) -> set[str]:
    """Informative ancestors within ``hops`` steps."""
    frontier, seen = {iri}, set()
    for _ in range(hops):
        frontier = {p for x in frontier for p in ont.informative_parents(x)} - seen
        seen |= frontier
    return seen


def relation(ont: Ontology, pred: str, gold: str) -> str:
    """How a wrongly predicted target relates to the gold target (informative hierarchy only)."""
    pg, pp = ont.informative_parents(gold), ont.informative_parents(pred)
    if pred in pg:
        return "parent"
    if gold in pp:
        return "child"
    if pg & pp:
        return "sibling"
    if pred in _up(ont, gold, 3) or gold in _up(ont, pred, 3):
        return "ancestor/descendant (<=3 hops)"
    return "unrelated"


RELATIONS = ["sibling", "parent", "child", "ancestor/descendant (<=3 hops)", "unrelated"]


def error_analysis(run: RunPredictions, onts: dict, test: list, val: list) -> dict:
    src, tgt = onts["source"], onts["target"]
    test_set, val_set = set(test), set(val)
    gold_of = {s: t for s, t in test}
    val_sources = {s for s, _ in val}

    fps, fns = [], []
    for (s, t), score in run.predictions.items():
        if (s, t) in test_set or (s, t) in val_set:
            continue
        item = {"src": s, "pred": t, "score": score}
        if s in gold_of:
            g = gold_of[s]
            item.update(gold=g, relation=relation(tgt, t, g),
                        high_overlap=token_jaccard(tgt[t].labels, tgt[g].labels) >= 0.5,
                        gold_rank=run.rank(s, g), gold_score=run.score(s, g))
        else:
            item["relation"] = "source mapped in validation only" if s in val_sources else "source has no reference"
        fps.append(item)
    predicted_for = {s: t for (s, t) in run.predictions}
    for s, t in test:
        if (s, t) not in run.predictions:
            fns.append({"src": s, "gold": t, "gold_rank": run.rank(s, t), "gold_score": run.score(s, t),
                        "predicted_other": predicted_for.get(s),
                        "src_single_label": len(src[s].labels) == 1, "tgt_single_label": len(tgt[t].labels) == 1})

    with_gold = [f for f in fps if "gold" in f]
    def rank_bin(r: int) -> str:
        if r == 1:
            return "1 (abstained)"  # gold is the best target, but rejected by θ or by mutual selection
        return "2-5" if r <= 5 else "6-10" if r <= 10 else ">10"

    rank_bins = Counter(rank_bin(f["gold_rank"]) for f in fns)
    return {
        "run": str(run.run_dir), "theta": run.theta, "n_predictions": len(run.predictions),
        "false_positives": len(fps),
        "fp_categories": {r: sum(f["relation"] == r for f in with_gold) for r in RELATIONS}
        | {k: sum(f["relation"] == k for f in fps) for k in ("source mapped in validation only", "source has no reference")},
        "fp_with_gold_high_label_overlap": sum(f["high_overlap"] for f in with_gold),
        "false_negatives": len(fns),
        "fn_gold_rank": dict(rank_bins),
        "fn_predicted_another_target": sum(f["predicted_other"] is not None for f in fns),
        "fn_single_label_source": sum(f["src_single_label"] for f in fns),
        "fn_single_label_target": sum(f["tgt_single_label"] for f in fns),
        "_fps": fps, "_fns": fns,
    }


# --------------------------------------------------------------------------- markdown


def _lab(ont: Ontology, iri: str, n: int = 2) -> str:
    labels = ont[iri].labels
    out = " / ".join(labels[:n])
    return out + (f" (+{len(labels) - n})" if len(labels) > n else "")


def error_examples_md(analysis: dict, onts: dict, k: int = 10, seed: int = 0) -> str:
    src, tgt = onts["source"], onts["target"]
    rng = random.Random(seed)
    fps = [f for f in analysis["_fps"] if "gold" in f]
    fns = analysis["_fns"]
    lines = ["# Error examples (final model, seed 42, test split)", "",
             f"Matching: max + CSLS + mutual NN, θ = {analysis['theta']:.3f} (chosen on validation). "
             f"{k} random false positives (among those whose source has a test reference) and "
             f"{k} random false negatives; seed {seed}. Scores are CSLS scores.", "",
             "## False positives", "",
             "| OMIM source | predicted ORDO target | score | gold ORDO target | gold score (rank) | relation |",
             "|---|---|---|---|---|---|"]
    for f in rng.sample(fps, min(k, len(fps))):
        lines.append(f"| {_lab(src, f['src'])} | {_lab(tgt, f['pred'])} | {f['score']:.3f} | {_lab(tgt, f['gold'])} "
                     f"| {f['gold_score']:.3f} ({f['gold_rank']}) | {f['relation']}{' · overlap' if f['high_overlap'] else ''} |")
    no_ref = [f for f in analysis["_fps"] if f["relation"] == "source has no reference"]
    lines += ["", f"## False positives whose source has no reference at all ({len(no_ref)} of "
              f"{analysis['false_positives']} FPs)", "",
              "These OMIM classes appear in neither the validation nor the test mappings. Each such prediction "
              "counts as a false positive, although some may be correct equivalences that are missing from the "
              f"references. {k} random examples:", "",
              "| OMIM source | predicted ORDO target | score |", "|---|---|---|"]
    for f in rng.sample(no_ref, min(k, len(no_ref))):
        lines.append(f"| {_lab(src, f['src'])} | {_lab(tgt, f['pred'])} | {f['score']:.3f} |")
    lines += ["", "## False negatives", "",
              "| OMIM source | gold ORDO target | gold score | gold rank | predicted instead |", "|---|---|---|---|---|"]
    for f in rng.sample(fns, min(k, len(fns))):
        other = _lab(tgt, f["predicted_other"]) if f["predicted_other"] else "— (no mapping)"
        lines.append(f"| {_lab(src, f['src'])} | {_lab(tgt, f['gold'])} | {f['gold_score']:.3f} | {f['gold_rank']} | {other} |")
    return "\n".join(lines) + "\n"


def categories_md(analyses: dict[str, dict]) -> str:
    names = list(analyses)
    lines = ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(str(fn(analyses[n])) for n in names) + " |")

    row("θ", lambda a: f"{a['theta']:.3f}")
    row("predictions", lambda a: a["n_predictions"])
    row("**false positives**", lambda a: a["false_positives"])
    for r in RELATIONS + ["source mapped in validation only", "source has no reference"]:
        row(f"&nbsp;&nbsp;{r}", lambda a, r=r: a["fp_categories"].get(r, 0))
    row("&nbsp;&nbsp;FP with gold label overlap ≥ 0.5", lambda a: a["fp_with_gold_high_label_overlap"])
    row("**false negatives**", lambda a: a["false_negatives"])
    for b in ("1 (abstained)", "2-5", "6-10", ">10"):
        row(f"&nbsp;&nbsp;gold rank {b}", lambda a, b=b: a["fn_gold_rank"].get(b, 0))
    row("&nbsp;&nbsp;source predicted another target", lambda a: a["fn_predicted_another_target"])
    row("&nbsp;&nbsp;single-label source", lambda a: a["fn_single_label_source"])
    row("&nbsp;&nbsp;single-label target", lambda a: a["fn_single_label_target"])
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- lexicon examples


def lexicon_examples_md(cfg_lex_run, onts: dict, syn: RunPredictions, syn_lex: RunPredictions, test: list,
                        k: int = 8, seed: int = 0) -> str:
    from contrastive_om.lexicon import build_lexicon

    rng = random.Random(seed)
    pooled = [c.labels for o in onts.values() for c in o]
    fixes = {"source": cfg_lex_run.task.get("source_label_fixes"), "target": None}
    lines = ["# Internal lexicon: examples", "",
             "Built exactly as in training (`lex.rule_scope: pooled`, comma inversion on, min rule count 20).", ""]
    for which, ont in onts.items():
        lx = build_lexicon(ont, cfg_lex_run.lex, fixes[which], rule_groups=pooled)
        s = lx.stats
        lines += [f"## {ont.name.upper()}", "",
                  f"{s['variants_total']} variants for {s['classes_with_variants']} classes "
                  f"({s['variants_by_mechanism']}); single-label classes with a variant: "
                  f"{s['single_label_classes_with_variants']} / {s['single_label_classes']}.", ""]
        if which == "source":
            lines += ["Mined rewrite rules (pooled over both ontologies):", "", "| rule | count | example synonym pair |",
                      "|---|---|---|"]
            for r in lx.rules:
                ex = r["examples"][0] if r["examples"] else ["", ""]
                lines.append(f"| `{r['rule']}` | {r['count']} | {ex[0]} ↔ {ex[1]} |")
            lines.append("")
        by_mech: dict[str, list] = {}
        for vs in lx.variants.values():
            for v in vs:
                key = "comma inversion / numerals / spelling (table)" if v.mechanism == "table" else \
                      "abbreviation" if v.mechanism == "abbrev" else "rewrite rule"
                by_mech.setdefault(key, []).append(v)
        for mech, vs in sorted(by_mech.items()):
            lines += [f"**{mech}** ({len(vs)}):", ""]
            for v in rng.sample(vs, min(5, len(vs))):
                lines.append(f"- {v.label} → *{v.variant}*" + (f" `({v.mechanism})`" if v.mechanism != "table" else ""))
            lines.append("")

    # gold pairs gained / lost by adding lex (same matching: cosine + argmax, θ on validation)
    src, tgt = onts["source"], onts["target"]
    test_set = set(test)
    tp_syn = set(syn.predictions) & test_set
    tp_lex = set(syn_lex.predictions) & test_set
    gained, lost = sorted(tp_lex - tp_syn), sorted(tp_syn - tp_lex)
    lines += ["## Test gold pairs gained / lost when adding `lex`", "",
              f"`syn` vs `syn_lex`, both with cosine + argmax and θ chosen on validation "
              f"({syn.theta:.2f} / {syn_lex.theta:.2f}): {len(tp_syn)} vs {len(tp_lex)} true positives; "
              f"**{len(gained)} gained, {len(lost)} lost** (description only, nothing was chosen on test).", ""]
    tied = sum(1 for s, t in gained if syn.score(s, t) >= 0.999 and syn_lex.score(s, t) >= 0.999)
    if lost:
        before = np.mean([syn.score(s, t) for s, t in lost])
        after = np.mean([syn_lex.score(s, t) for s, t in lost])
        lines += [f"Reading: {tied} of the {len(gained)} gained pairs score ≥ 0.999 under *both* models, i.e. "
                  f"they are exact-label ties broken differently by argmax, not an effect of `lex`. The lost pairs "
                  f"are a real effect: their cosine drops from {before:.3f} (syn) to {after:.3f} (syn_lex), just "
                  f"below the same validation θ. Adding variants compresses the top of the score range for "
                  f"near-exact matches.", ""]
    for title, pairs in (("Gained", gained), ("Lost", lost)):
        lines += [f"**{title}** ({min(k, len(pairs))} random):", "", "| OMIM | ORDO | syn score | syn_lex score |",
                  "|---|---|---|---|"]
        for s, t in rng.sample(pairs, min(k, len(pairs))):
            lines.append(f"| {_lab(src, s)} | {_lab(tgt, t)} | {syn.score(s, t):.3f} | {syn_lex.score(s, t):.3f} |")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures


def _style(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _figure(w, h):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    return fig, ax


def plot_threshold_curve(curve: list[dict], theta: float, dest: Path, title: str) -> None:
    fig, ax = _figure(7, 4)
    _style(ax)
    th = [c["threshold"] for c in curve]
    at = int(np.argmin([abs(t - (th[0] + 0.08 * (th[-1] - th[0]))) for t in th]))  # where curves are apart
    for key, color, name in (("precision", BLUE, "Precision"), ("recall", ORANGE, "Recall"), ("f1", AQUA, "F1")):
        ys = [c[key] for c in curve]
        ax.plot(th, ys, color=color, linewidth=2, label=name)
        ax.annotate(name, (th[at], ys[at]), xytext=(0, 7), textcoords="offset points", color=INK2, fontsize=9,
                    ha="center")
    ax.axvline(theta, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"chosen θ = {theta:.3f}", (theta, 1.0), xytext=(4, -2), textcoords="offset points",
                color=INK2, fontsize=9, va="top")
    ax.set_xlabel("threshold θ (CSLS score)", color=INK2)
    ax.set_ylabel("validation score", color=INK2)
    ax.set_ylim(0, 1.02)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(dest, dpi=200)


def plot_ablation(rows: list[dict], dest: Path) -> None:
    """Dot plot (positions, so a non-zero axis is honest): validation F1 decides, test F1 is reported."""
    fig, ax = _figure(8, 0.34 * len(rows) + 1.4)
    _style(ax, grid_axis="x")
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.plot([r["val_f1"], r["test_f1"]], [yi, yi], color=GRID, linewidth=2, zorder=1)
    ax.scatter([r["val_f1"] for r in rows], y, s=60, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3,
               label="validation F1 (chooses)")
    ax.scatter([r["test_f1"] for r in rows], y, s=60, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, marker="s",
               zorder=3, label="test F1 (reported)")
    for yi, r in zip(y, rows):
        ax.annotate(f"{r['val_f1']:.3f}", (r["val_f1"], yi), xytext=(-6, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=8, color=INK2)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r.get("chosen"):
            tick.set_fontweight("bold")
            tick.set_color(INK)
    ax.set_xlim(0.36, 0.78)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("F1  (bold = chosen on validation)", color=INK2)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(dest, dpi=200)


def plot_tau(rows: list[dict], dest: Path) -> None:
    fig, ax = _figure(5.5, 3.6)
    _style(ax)
    taus = [r["tau"] for r in rows]
    for key, color, name in (("val_f1", BLUE, "validation F1"), ("test_f1", ORANGE, "test F1")):
        ys = [r[key] for r in rows]
        ax.plot(taus, ys, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=name)
    ax.set_xscale("log")
    ax.set_xticks(taus, [f"{t:g}" for t in taus])
    ax.minorticks_off()
    ax.set_xlabel("temperature τ  (cosine + argmax matching)", color=INK2)
    ax.set_ylabel("F1", color=INK2)
    ax.set_title("Temperature sweep (E3a)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(dest, dpi=200)


def choose_subtree(tgt: Ontology, pairs: list, min_children: int = 12, max_children: int = 40) -> str:
    """An ORDO parent whose children have the most gold partners (within a readable size)."""
    tgt_with_gold = {t for _, t in pairs}
    best, best_n = None, -1
    for c in tgt:
        kids = c.children
        n = len(kids & tgt_with_gold)
        if min_children <= len(kids) <= max_children * 3 and min_children <= n <= max_children and n > best_n:
            best, best_n = c.iri, n
    if best is None:
        raise ValueError("no suitable subtree")
    return best


def plot_umap(runs: dict[str, RunPredictions], onts: dict, pairs: list, parent: str, dest: Path, seed: int = 42) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    src, tgt = onts["source"], onts["target"]
    kids = tgt[parent].children
    gold = sorted((s, t) for s, t in pairs if t in kids)
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 5.4), facecolor=SURFACE)
    stats = {}
    for ax, (name, run) in zip(np.atleast_1d(axes), runs.items()):
        s_vecs = run.src_emb.class_vecs[[run.src_index[s] for s, _ in gold]]
        t_vecs = run.tgt_emb.class_vecs[[run.tgt_index[t] for _, t in gold]]
        xy = umap.UMAP(n_neighbors=10, min_dist=0.3, metric="cosine", random_state=seed, compatibility_layout=True).fit_transform(
            np.vstack([s_vecs, t_vecs]))
        n = len(gold)
        for i in range(n):
            ax.plot([xy[i, 0], xy[n + i, 0]], [xy[i, 1], xy[n + i, 1]], color=AXIS, linewidth=0.9, zorder=1)
        ax.scatter(xy[n:, 0], xy[n:, 1], s=46, color=BLUE, edgecolor=SURFACE, linewidth=1.5, label="ORDO class", zorder=3)
        ax.scatter(xy[:n, 0], xy[:n, 1], s=46, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, marker="s",
                   label="gold-matched OMIM class", zorder=3)
        dist = float(np.mean(1 - np.sum(s_vecs * t_vecs, axis=1)))
        stats[name] = {"mean_gold_pair_cosine_distance": dist, "pairs": n}
        ax.set_title(f"{name}: mean cosine distance of gold pairs {dist:.3f}", color=INK, fontsize=10, loc="left")
        ax.set_facecolor(SURFACE)
        ax.set_xticks([]), ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=INK2, fontsize=9, loc="lower center", ncol=2)
    fig.suptitle(f"UMAP of ORDO subtree “{tgt[parent].labels[0]}” and its gold OMIM matches (lines = gold pairs)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(dest, dpi=200)
    return stats


# --------------------------------------------------------------------------- driver


def run_analysis(results_dir: str | Path = "results") -> dict:
    import pandas as pd

    results_dir = Path(results_dir)
    figs = results_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    summary = results_dir / "summary.csv"
    final_dir = latest_run(summary, "final", seed=42)
    cfg = load_config(final_dir / "config.yaml")
    onts = load_task_ontologies(cfg)
    val, test = ev.read_mappings(cfg.task.val_refs), ev.read_mappings(cfg.task.test_refs)

    log.info("reproducing predictions")
    final = RunPredictions(final_dir, FINAL_MATCH, onts)
    pre = RunPredictions(latest_run(summary, "pretrained"), FINAL_MATCH, onts)
    none = RunPredictions(latest_run(summary, "syn"), CHAIN_MATCH, onts)
    filt = RunPredictions(latest_run(summary, "neg_sibling_filtered"), CHAIN_MATCH, onts)
    syn_lex = RunPredictions(latest_run(summary, "syn_lex"), CHAIN_MATCH, onts)

    # 1. error categories
    analyses = {
        "pre-trained (CSLS+mutual)": error_analysis(pre, onts, test, val),
        "final (CSLS+mutual)": error_analysis(final, onts, test, val),
        "E2 none (cosine+argmax)": error_analysis(none, onts, test, val),
        "E2 sibling_filtered (cosine+argmax)": error_analysis(filt, onts, test, val),
    }
    public = {k: {kk: vv for kk, vv in a.items() if not kk.startswith("_")} for k, a in analyses.items()}
    (results_dir / "error_analysis.json").write_text(json.dumps(public, indent=2))

    # 2. examples
    md = error_examples_md(analyses["final (CSLS+mutual)"], onts)
    md += "\n## Error categories (test split)\n\n" + categories_md(analyses)
    (results_dir / "error_examples.md").write_text(md)

    # 3. lexicon examples
    (results_dir / "lexicon_examples.md").write_text(
        lexicon_examples_md(syn_lex.cfg, onts, none, syn_lex, test))

    # 4. UMAP
    parent = choose_subtree(onts["target"], test + val)
    umap_stats = plot_umap({"pre-trained": pre, "final": final}, onts, test + val, parent, figs / "umap_subtree.png")

    # 5. plots
    eval_dir = final_dir / f"eval-{final.cfg.hash('match')}"
    plot_threshold_curve(json.loads((eval_dir / "threshold_curve.json").read_text()), final.theta,
                         figs / "threshold_curve_final.png", "Final model: validation P / R / F1 vs θ")
    d = pd.read_csv(summary)
    plot_ablation(ablation_rows(d), figs / "ablation_f1.png")
    tau_rows = []
    for name, tau in (("temp_0.02", 0.02), ("neg_sibling_filtered", 0.05), ("temp_0.1", 0.1)):
        r = d[(d.name == name) & (d.scoring == "cosine") & (d.selection == "argmax")].iloc[-1]
        tau_rows.append({"tau": tau, "val_f1": r.val_f1, "test_f1": r.test_f1})
    plot_tau(tau_rows, figs / "tau_sweep.png")

    out = {"final_run": str(final_dir), "umap_subtree": parent, "umap": umap_stats,
           "figures": sorted(str(p) for p in figs.glob("*.png"))}
    (results_dir / "analysis_summary.json").write_text(json.dumps(out, indent=2))
    return {"categories": public, **out}


def ablation_rows(d) -> list[dict]:
    """The decision chain, in order, with the chosen setting of each step marked."""

    def pick(name, **match):
        rows = d[d.name == name]
        for k, v in match.items():
            rows = rows[rows[k] == v]
        return rows.iloc[-1]

    chain = [
        ("string match", "string_match", {}, False),
        ("pre-trained (E0)", "pretrained", {"scoring": "cosine"}, False),
        ("E1 syn", "syn", {}, True),
        ("E1 syn + lex", "syn_lex", {}, False),
        ("E2 + sibling", "neg_sibling", {}, False),
        ("E2 + sibling_filtered", "neg_sibling_filtered", {}, True),
        ("E2 + hierarchy", "neg_hierarchy", {}, False),
        ("E3a τ = 0.02", "temp_0.02", {}, False),
        ("E3a τ = 0.1", "temp_0.1", {}, False),
        ("E4 mean", "final", {"experiment": "E4", "class_repr": "mean"}, False),
        ("E5 cosine + mutual", "final", {"experiment": "E5", "scoring": "cosine", "selection": "mutual"}, False),
        ("E5 cosine + stable marriage", "final", {"experiment": "E5", "scoring": "cosine", "selection": "stable_marriage"}, False),
        ("E5 CSLS + argmax", "final", {"experiment": "E5", "scoring": "csls", "selection": "argmax"}, False),
        ("E5 CSLS + mutual", "final", {"experiment": "E5", "scoring": "csls", "selection": "mutual"}, True),
        ("E5b + neighbors λ = 0.1", "final", {"experiment": "E5b", "neighbor_lambda": 0.1}, False),
        ("final + lex (check)", "final_lex", {}, False),
    ]
    rows = []
    for label, name, match_, chosen in chain:
        r = pick(name, **match_)
        rows.append({"label": label, "val_f1": float(r.val_f1), "test_f1": float(r.test_f1), "chosen": chosen})
    return rows
