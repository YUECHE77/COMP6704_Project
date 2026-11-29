#!/bin/bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
DATA_ROOT="${DATA_ROOT:-./data}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python reproduce.py \
    --model-path Weights/Replay_seed_22.pth \
    --seed 22 \
    --data-root "${DATA_ROOT}" \
    --output Reproduce/Replay/seed_22.txt

CUDA_VISIBLE_DEVICES="${GPU_ID}" python reproduce.py \
    --model-path Weights/ERACE_seed_33.pth \
    --seed 33 \
    --data-root "${DATA_ROOT}" \
    --output Reproduce/ERACE/seed_33.txt

CUDA_VISIBLE_DEVICES="${GPU_ID}" python reproduce.py \
    --model-path Weights/DERPP_seed_11.pth \
    --seed 11 \
    --data-root "${DATA_ROOT}" \
    --output Reproduce/DERPP/seed_11.txt
