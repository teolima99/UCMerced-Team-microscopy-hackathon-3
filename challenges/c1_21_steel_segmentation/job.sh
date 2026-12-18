#!/bin/bash
# Trains NAME:SEED ... on one GPU, WORKERS at a time. On the cluster the job script activates the environment and sets TORCH_HOME.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
printf '%s\n' "$@" | xargs -P "${WORKERS:-3}" -n 1 python train.py
