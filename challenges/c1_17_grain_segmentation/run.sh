#!/bin/bash
# Everything: 15 minutes of GPU for two networks, the rest on the CPU. OUT is the folder for large files.
set -e -o pipefail
OUT=${OUT:-../../outputs/c1_17}; LOCK=${LOCK:-}
mkdir -p $OUT
python channels.py $OUT/channels.json
python simulate.py $OUT/train.npz 3000 A 0
python simulate.py $OUT/dev.npz 100 A 500000
python simulate.py $OUT/testA.npz 200 A 600000
python simulate.py $OUT/testB.npz 200 B 700000
$LOCK python net.py $OUT/train.npz
export CUDA_VISIBLE_DEVICES=                             # from here on the CPU is enough
python evaluate.py $OUT | tee $OUT/simulated.txt
python real.py $OUT | tee $OUT/real.txt
python control.py $OUT | tee $OUT/control.txt
python resolution.py | tee $OUT/resolution.txt
if [ -n "$GRAINBOT" ]; then python grainbot.py $GRAINBOT $OUT | tee $OUT/grainbot.txt; fi
python hollows.py $OUT $GRAINBOT | tee $OUT/hollows.txt
python figure.py $OUT
