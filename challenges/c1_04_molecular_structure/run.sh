#!/bin/bash
# Reproduces every number and the figure. Needs: ppafm, pyopencl with a CPU OpenCL runtime (pocl-binary-distribution),
# rdkit, netCDF4, scipy, matplotlib, pillow. Measured data: set DATA_104 to the unpacked "HRAFM-exp-images" folder.
set -e
export OMP_NUM_THREADS=1 POCL_MAX_PTHREAD_COUNT=1
python make_sims.py 4            # candidates (nominal tip) and simulated measurements (random tip, pose, noise)
python evaluate.py --score       # side group: height series against the closest image only; confidence scale
python make_sims.py --hard       # stress test: a tip outside the calibrated range
python evaluate.py --hard
python core_id.py                # which aromatic core
POCL_MAX_PTHREAD_COUNT=4 python real.py   # measured PTCDA and TOAT-Cl-2Br series
python none_of_these.py          # refusal threshold
python figure.py
python meteorite_crops.py          # meteorite series: one window per molecule and height
python meteorite.py 4             # the same method on them, nothing retuned; controls PTCDA and TOAT
python outline_check.py 4         # do the rings add anything to the outline?
python figure_meteorite.py
python bug_checks.py 4            # image size, contrast, tip range, core step: is the negative result our mistake?
