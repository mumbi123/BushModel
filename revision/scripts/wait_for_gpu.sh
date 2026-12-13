#!/bin/bash

source /data/yahyaisaac/envs/mml/bin/activate
cd /data/yahyaisaac/mml

echo "$(date): Waiting for an available GPU"

while true; do
    for gpu in 0 1; do

        used=$(nvidia-smi -i "$gpu" \
            --query-gpu=memory.used \
            --format=csv,noheader,nounits)

        if [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -lt 100 ]; then

            echo "$(date): GPU $gpu is available"

            CUDA_VISIBLE_DEVICES=$gpu python -u \
                train_revision.py \
                --mode dual \
                --seed 42 \
                --batch-sizes 4 4 4 \
                > revision/logs/dual_seed42_progressive_bs4.log 2>&1

            status=$?

            echo "$(date): Training exited with status $status"
            exit "$status"
        fi
    done

    echo "$(date): Both GPUs occupied. Checking again in 60 seconds."

    sleep 60
done
