#!/bin/bash

set -euo pipefail

source /data/yahyaisaac/envs/mml/bin/activate
cd /data/yahyaisaac/mml

export CUDA_VISIBLE_DEVICES=""

runs=(
    dual_seed42
    dual_seed7
    dual_seed5
    dual_seed42_bs4-4-4
    dual_seed42_no_progressive_bs4-4-4
    no_cbam_dual_seed42_bs4-4-4
)

for run in "${runs[@]}"; do

    echo "$(date): Evaluating final checkpoint: $run"

    python -u evaluate_revision.py \
        --run "$run" \
        --split test \
        --batch 2 \
        --final \
        2>&1 | tee "revision/logs/eval_${run}_final.log"

    echo "$(date): Completed $run"

done

echo "$(date): All final evaluations completed"
