#!/bin/bash
# Example training script for World Model

# Basic training
python train_wm.py \
    --data encoded_data/dataset_2.pt \
    --output-dir checkpoints \
    --pretrain-steps 1000 \
    --batch-size 256 \
    --horizon 32 \
    --lr 2e-5 \
    --device cuda

# Longer training with more steps
# python train_wm.py \
#     --data encoded_data/dataset.pt \
#     --output-dir checkpoints \
#     --pretrain-steps 5000 \
#     --batch-size 512 \
#     --horizon 64 \
#     --lr 1e-3 \
#     --save-interval 200 \
#     --device cuda

