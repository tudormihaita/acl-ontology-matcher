#!/usr/bin/env bash
# Reproduce every row of results/summary.csv and all analysis outputs, in the order they were
# produced (each experiment's config already inherits the previous step's validation winner).
#
# Usage: bash scripts/reproduce_all.sh
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cli() { uv run python -m contrastive_om.cli "$@"; }
latest() { ls -d runs/*-"$1" | tail -1; }

bash scripts/download_data.sh
cli stats --config configs/base.yaml

# B and E0: references (no training)
cli run --config configs/string_match.yaml
cli run --config configs/pretrained.yaml

# E1 positives, E2 hard negatives, E3a temperature (training runs)
for c in syn syn_lex neg_sibling neg_sibling_filtered neg_hierarchy temp_0.02 temp_0.1; do
  cli run --config "configs/$c.yaml"
done

# Final training configuration, seed 42, then E4 / E5 / E5b (inference only, chained on validation)
cli run --config configs/final.yaml
uv run python scripts/inference_ablations.py "$(latest final)"

# Seeds: seed 42 re-evaluated with the final matching settings, then seeds 43 and 44
cli evaluate --run "$(latest final)" --set experiment=S
for s in 43 44; do
  cli run --config configs/final.yaml --set seed=$s --set experiment=S
done

# Pre-declared lexicon check, and E0 under the final matching settings (fair training effect)
cli run --config configs/final_lex.yaml
cli evaluate --run "$(latest pretrained)" --set experiment=E0 --set match.scoring=csls --set match.selection=mutual

# Analysis: error categories, examples, figures
cli analyze
cli summary
