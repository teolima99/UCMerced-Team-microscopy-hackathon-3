#!/bin/bash
# All tables and the figure. The settings follow from the development surfaces by the rule in choose.py. Usage: bash run.sh [skipdev]
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"; root=$(cd ../.. && pwd); py=$root/venvs/c3_05/bin/python; out=$root/outputs/c3_05; mkdir -p "$out"
[ "$1" = skipdev ] || $py benchmark_time.py dev
$py analyse.py dev > "$out/dev.txt"
$py choose.py | tee "$out/choose.txt"
$py copc.py; $py analyse.py copc > "$out/copc.txt"
$py separation.py > "$out/separation.txt"
$py benchmark_time.py test
$py analyse.py test > "$out/test.txt"
$py copc_width.py > "$out/copc_width.txt"
$py robust.py > "$out/robust.txt"
$py figure.py
# Error of the energy against time (about 50 minutes, one process) and the maps of the energy
$py time_curve.py dev; $py time_curve.py test; $py time_curve.py table > "$out/time_curve.txt"
$py time_cause.py > "$out/time_cause.txt"
$py time_figure.py curve; $py time_figure.py maps
# Where the error of the total energy sits, and a stiffer bulk part (25 minutes)
$py time_slope.py read; $py time_slope.py old > "$out/time_slope_old.txt"; $py time_slope.py new > "$out/time_slope_new.txt"; $py time_slope.py figure
# The stiffer bulk part on 24 new surfaces in the full simulator, and with steeper slopes (27 minutes)
$py time_slope_check.py; $py time_slope_check.py table > "$out/time_slope_check.txt"
echo ALL DONE
