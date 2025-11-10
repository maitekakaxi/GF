#!/usr/bin/env bash
# -------------------------------------------------- #
GPUS=$1
# -------------------------------------------------- #
GPUS_PER_NODE=$(($GPUS<8?$GPUS:8))
MASTER_PORT=${MASTER_PORT:-28596}

# specify your own args:
torchrun \
    --nproc_per_node=$GPUS_PER_NODE \
    --master_port=$MASTER_PORT \
    train.py \
    --batch_size=16 \
    --train_set=/mnt/data/train \
    --valid_set=/mnt/data/validation \
    --name=/mnt/data/log \
    --workers=8