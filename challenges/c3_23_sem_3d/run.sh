#!/bin/bash
# Reproduces the table of the README: every task, our program (solution.py) and the simple rival (rival.py), through the organisers' evaluate.py,
# with a new simulator for every sample. Nothing else may use port 8300. S3-b and c need a graphics card. Samples and tasks can be chosen:
#     SEEDS="3" TASKS="S2-a S3-a" bash run.sh
set -e
cd "$(dirname "$0")/../.."
export EDMORE="$PWD/ext/EDMORE" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for t in ${TASKS:-S2-a S2-b S2-c S2-d S3-a S3-b S3-c S3-d}; do
  for p in solution rival; do
    python ext/MLM3_Challenges/sem_3d_surface/evaluate.py --solution "challenges/c3_23_sem_3d/$p.py" --task "$t" --seeds ${SEEDS:-401 402 403} --fresh-twin --out "outputs/c3_23/$p"
  done
done
