#!/bin/bash
# Example training script for World Model

# Basic training
python train_wm.py \
    --data encoded_data/dataset_2.pt \
    --output-dir checkpoints/v1 \
    --pretrain-steps 2000 \
    --batch-size 256 \
    --horizon 32 \
    --lr 2e-5 \
    --device cuda \
    --scheduler-gamma 0.95 \
    --scheduler-step-size 1


