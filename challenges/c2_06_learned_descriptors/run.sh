#!/bin/bash
# Everything, in order, on one GPU. parallel_job.sh does the same with 4 trainings at a time (41 minutes on an RTX PRO 6000).
set -e
python ising.py
t() { python train.py "$@"; }
for s in 0 1 2; do t net_j1j2_learned_s$s j1j2_train cnn sample $s; done
t net_j1j2_learned_J1only j1j2_trainj1 cnn sample 0
t net_j1j2_condition j1j2_train cnn condition 0
t net_j1j2_imposed j1j2_train cnn imposed 0
t net_j1j2_mlp j1j2_train mlp sample 0
for s in 0 1 2; do t net_aniso_learned_s$s aniso_train cnn sample $s; done
t net_aniso_imposed aniso_train cnn imposed 0
python evaluate.py j1j2 dev
python evaluate.py j1j2 test
python evaluate.py j1j2 test harsh
python evaluate.py aniso test
python evaluate.py flip
python evaluate.py cost
C206_DEVICE=cpu python inverse.py
C206_DEVICE=cpu python checks.py
python figure.py
