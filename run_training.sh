#!/bin/bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
DATA_ROOT="${DATA_ROOT:-./data}"

for seed in 11 22 33
do
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
        --method vanilla \
        --seed "${seed}" \
        --epoch 20 \
        --learning-rate 0.1 \
        --data-root "${DATA_ROOT}" \
        --output "Results/Vanilla/seed_${seed}.txt"
done

for seed in 11 22 33
do
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
        --method replay \
        --seed "${seed}" \
        --epoch 20 \
        --learning-rate 0.1 \
        --data-root "${DATA_ROOT}" \
        --output "Results/Replay/seed_${seed}.txt"
done

for seed in 11 22 33
do
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
        --method erace \
        --seed "${seed}" \
        --epoch 20 \
        --learning-rate 0.1 \
        --data-root "${DATA_ROOT}" \
        --output "Results/ERACE/seed_${seed}.txt"
done

for seed in 11 22 33
do
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
        --method derpp \
        --seed "${seed}" \
        --derpp-alpha 0.5 \
        --derpp-beta 0.5 \
        --epoch 20 \
        --learning-rate 0.1 \
        --data-root "${DATA_ROOT}" \
        --output "Results/DERPP/seed_${seed}.txt"
done
