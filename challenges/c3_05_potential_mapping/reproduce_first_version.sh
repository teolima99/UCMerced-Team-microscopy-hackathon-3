#!/bin/bash
# Reruns the first version's original experiments with his original code and settings. Usage: bash reproduce_first_version.sh OUT_DIR
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd)
out=${1:-$root/outputs/c3_05/reproduction}; mkdir -p "$out"
py=$root/venvs/c3_05/bin/python; tv=$root/ext/TipVoxel; data=$root/data/3.5/CoPc_Current_FrequencyShift_clean.h5
cd "$here/first_version"
TIPVOXEL_DIR=$tv $py test_solution.py > "$out/tests.log" 2>&1 || echo "tests failed, see tests.log"
$py benchmark.py --tipvoxel-dir "$tv" --out "$out/synthetic" --fixture-dir "$out/fixtures" --budget 120 --calibration 20 --cases 2 \
    --policies adaptive spacefill random hybrid > "$out/synthetic.log" 2>&1 &
run() { $py reconstruct.py --tipvoxel-dir "$tv" --data "$data" --out "$out/copc_$1" --budget "$2" --calibration 24 --centers "$3" \
    --candidate-xy 17 --spring-constant 2080 --seed 42 --policy "$1" > "$out/copc_$1.log" 2>&1; }
(run adaptive 160 7; run hybrid 160 7) & (run spacefill 160 7; run focused 260 9) &
wait
$py evaluate_copc.py --data "$data" --runs "$out"/copc_adaptive "$out"/copc_spacefill "$out"/copc_hybrid "$out"/copc_focused \
    --out "$out/validation" > "$out/validation.log" 2>&1
$py sensitivity.py --run "$out/copc_adaptive" --out "$out/sensitivity" > "$out/sensitivity.log" 2>&1
echo REPRODUCTION DONE
