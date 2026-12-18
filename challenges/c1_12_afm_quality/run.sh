#!/bin/bash
# From the repository root: bash challenges/c1_12_afm_quality/run.sh "FOLDER WITH THE .nhf FILES" [WEIGHTS OF FIRST'S NETWORK, .pt]
set -e
export OMP_NUM_THREADS=1
C=challenges/c1_12_afm_quality
mkdir -p outputs/1.12
python $C/data.py "$1"
python $C/places.py > outputs/1.12/places.log
python $C/real.py > outputs/1.12/real.log
python $C/degrade.py > outputs/1.12/degrade.log
python $C/flat_check.py > outputs/1.12/flat_check.log
if [ -n "$2" ]; then python $C/cnn_check.py "$2" > outputs/1.12/cnn.log; else echo "no network weights given: cnn_check.py skipped"; fi
python $C/grade_test.py > outputs/1.12/grade.log
python $C/smooth_check.py > outputs/1.12/smooth_check.log
python $C/figure.py
python $C/figure_grades.py
