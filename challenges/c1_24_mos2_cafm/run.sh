#!/bin/bash
# bash run.sh DATA: every number and the figure. 3 processes at most, no GPU.
set -e
DATA=$(realpath "$1"); cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; mkdir -p results; rm -f results/injection_set2.csv
python3 analyse.py $DATA
python3 checks.py $DATA > results/checks.txt
python3 shift_check.py $DATA
(python3 evaluate.py $DATA 2 30; for d in 1 2; do python3 evaluate.py empty $DATA $d; done > results/nothing_written.txt; python3 evaluate.py summary 2 > results/injection_summary.txt) &
(echo "series 1 (choice of the threshold)"; python3 tune_baseline.py $DATA; echo "series 2 (what each threshold gives on the test)"; python3 tune_baseline.py $DATA 2) > results/baseline_threshold.txt
python3 series_baseline.py tune $DATA
python3 series_baseline.py run $DATA other 30 &
python3 series_baseline.py run $DATA same 30
wait
for v in same other; do python3 series_baseline.py summary $v > results/series_baseline_$v.txt; done
python3 series_baseline.py real $DATA > results/series_baseline_real.txt
python3 figure.py $DATA
