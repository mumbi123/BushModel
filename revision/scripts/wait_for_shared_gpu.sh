#!/bin/bash

set -eu

source /data/yahyaisaac/envs/mml/bin/activate
cd /data/yahyaisaac/mml

exec 9>revision/shared_scheduler.lock
flock -n 9 || {
    echo "Shared scheduler already running."
    exit 1
}

echo "$(date): Shared-encoder experiment queued"

while true; do
    for gpu in 0 1; do

        used=$(nvidia-smi -i "$gpu" \
            --query-gpu=memory.used \
            --format=csv,noheader,nounits)

        if [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -lt 100 ]; then

            sleep 10

            used=$(nvidia-smi -i "$gpu" \
                --query-gpu=memory.used \
                --format=csv,noheader,nounits)

            if ! [[ "$used" =~ ^[0-9]+$ ]] || [ "$used" -ge 100 ]; then
                continue
            fi

            echo "$(date): GPU $gpu available"

            echo "$(date): Starting smoke test"

            if CUDA_VISIBLE_DEVICES=$gpu python -u \
                train_revision_shared.py \
                --mode dual \
                --seed 42 \
                --no-progressive \
                --batch-sizes 4 4 4 \
                --smoke \
                > revision/logs/shared_smoke.log 2>&1
            then
                echo "$(date): Smoke test passed"
            else
                echo "$(date): Smoke test failed"
                exit 1
            fi

            echo "$(date): Starting full training"

            if CUDA_VISIBLE_DEVICES=$gpu python -u \
                train_revision_shared.py \
                --mode dual \
                --seed 42 \
                --no-progressive \
                --batch-sizes 4 4 4 \
                > revision/logs/shared_seed42.log 2>&1
            then
                echo "$(date): Shared training completed"
                exit 0
            else
                echo "$(date): Shared training failed"
                exit 1
            fi

        fi
    done

    echo "$(date): Both GPUs occupied. Retrying in 60 seconds."
    sleep 60
done
