#!/bin/bash

set -euo pipefail

source /data/yahyaisaac/envs/mml/bin/activate
cd /data/yahyaisaac/mml

export CUDA_VISIBLE_DEVICES=""

runs=(
    dual_seed42
    dual_seed7
    dual_seed5
    seg_seed42
    cls_seed42
    dual_seed42_no_progressive_bs4-4-4
    dual_seed42_bs4-4-4
    shared_dual_seed42_no_progressive_bs4-4-4
)

for run in "${runs[@]}"; do

    echo "$(date): Evaluating $run"

    python -u evaluate_revision.py \
        --run "$run" \
        --split test \
        --batch 2 \
        2>&1 | tee "revision/logs/eval_${run}.log"

    echo "$(date): Completed $run"

done

echo "$(date): Evaluating shared full model"

python -u evaluate_revision.py \
    --run shared_dual_seed42_no_progressive_bs4-4-4 \
    --split test \
    --batch 2 \
    --final \
    2>&1 | tee revision/logs/eval_shared_final.log

echo "$(date): All evaluations completed"
