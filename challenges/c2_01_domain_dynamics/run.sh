#!/bin/bash
# Everything from the organisers' GIFs to the figure, about 2 minutes on one core.
# Usage: bash run.sh FOLDER      (the "output" folder of challenge 2.1 in the organisers' repository)
set -e
H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$H/results"
python3 "$H/decode.py" "$1" "$H/results/decoded.npz"
python3 "$H/select_model.py" "$H/results/decoded.npz" | tee "$H/results/select_model.txt"
python3 "$H/test.py" "$H/results/decoded.npz" "$H/results" | tee "$H/results/test.txt"
python3 "$H/analysis.py" "$H/results/decoded.npz" "$H/results" | tee "$H/results/analysis.txt"
python3 "$H/figure.py" "$H/results/decoded.npz" "$H/results" "$H/result.png"
python3 "$H/height.py" "$H/results/decoded.npz" "$H/height.png" | tee "$H/results/height.txt"
python3 "$H/robustness.py" "$H/results/decoded.npz" | tee "$H/results/robustness.txt"
python3 "$H/controls.py" "$H/results/decoded.npz" | tee "$H/results/controls.txt"
rm "$H/results/decoded.npz" "$H/results/maps.npz"                 # large, rebuilt in seconds
