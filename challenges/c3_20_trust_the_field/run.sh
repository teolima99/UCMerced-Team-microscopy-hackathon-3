#!/bin/bash
# Reproduces every number. Needs numpy, scipy, pandas, matplotlib, pillow and the starter kit (see README). About 25 minutes with 2 processes.
set -e
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; O=../../outputs/3.20; mkdir -p $O results
python3 evaluate.py validation 100 600 $O/val.csv 2
python3 tune_baseline.py $O/val.csv
python3 check_maps.py
python3 evaluate.py test 100 600 $O/test.csv 2
python3 evaluate.py stress 40 $O/stress_test.csv 2 8000
python3 real.py > /dev/null                       # real vacuum holograms
python3 report.py $O/test.csv $O/stress_test.csv
python3 fair_gate.py 2                            # the kit's rule with a forecast of its own
python3 vacuum_check.py 100 2                     # wrong reference against an area without specimen
python3 level_check.py 2                          # both rules at every strictness, on 7200 new scenes; about 12 minutes
python3 figure.py
# real specimen: download the four files of Zenodo 21108532 (3.4 GB) into data/3.20/magnetite first
M=../../data/3.20/magnetite
if [ -f $M/stack_obj_minus.dm4 ]; then python3 magnetite_prepare.py $M $O/magnetite_bin4.npz; python3 magnetite.py $O/magnetite_bin4.npz; fi
