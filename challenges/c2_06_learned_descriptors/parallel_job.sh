#!/bin/bash
# The whole study as one job on one large GPU: simulate, train 11 networks, 4 at a time, evaluate.
set -eo pipefail
cd "$(dirname "$0")"
export C206_DATA="${C206_DATA:-../../outputs/2.6}" OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p $C206_DATA; rm -f $C206_DATA/net_*.pt results_*.json
nvidia-smi --query-gpu=name --format=csv,noheader
(while sleep 20; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; done > /tmp/util) & U=$!
date; python ising.py; date
cat > /tmp/jobs <<'J'
net_j1j2_learned_s0 j1j2_train cnn sample 0
net_j1j2_learned_s1 j1j2_train cnn sample 1
net_j1j2_learned_s2 j1j2_train cnn sample 2
net_aniso_learned_s0 aniso_train cnn sample 0
net_aniso_learned_s1 aniso_train cnn sample 1
net_aniso_learned_s2 aniso_train cnn sample 2
net_j1j2_learned_J1only j1j2_trainj1 cnn sample 0
net_j1j2_condition j1j2_train cnn condition 0
net_j1j2_imposed j1j2_train cnn imposed 0
net_aniso_imposed aniso_train cnn imposed 0
net_j1j2_mlp j1j2_train mlp sample 0
J
xargs -P 4 -L 1 python train.py < /tmp/jobs
date; export OMP_NUM_THREADS=4
python evaluate.py j1j2 test > /tmp/a & A=$!
python evaluate.py aniso test > /tmp/b & B=$!
python evaluate.py flip > /tmp/c & C=$!
python evaluate.py j1j2 dev > /tmp/d & E=$!
python evaluate.py j1j2 test harsh > /tmp/e & F=$!
r=0; for p in $A $B $C $E $F; do wait $p || r=1; done
for f in a b c d e; do echo "== $f"; cat /tmp/$f; done
python evaluate.py cost; grep -m1 "model name" /proc/cpuinfo
kill $U; awk '{s+=$1} END {print "mean GPU use", s/NR, "%"}' /tmp/util
echo RESULTS; tar cJ results_*.json | base64; echo END; date; exit $r
