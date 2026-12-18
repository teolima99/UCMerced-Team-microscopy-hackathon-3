#!/bin/sh
# The kit scorer, one GUI at a time (one twin in memory at a time). Usage: sh run_scored.sh LEVEL SEED [SOLUTION.py]
#   MLM3=folder of the kit (EDMORE next to it); GUIS="sem" runs only one of the three GUIs.
# Each run gets its own network and its own image folder (unshare, Linux): the twins use fixed ports and the SEM twin
# keeps the acquired images in a folder of the kit. Otherwise a second twin on the same machine could be tested
# instead, or its images be counted.
L=$1; S=$2; A=${3:-agent.py}
N=L${L}_seed${S}; [ "$A" = agent.py ] || N=${A%.py}_$N
MLM3=${MLM3:-$(pwd)/../../ext/MLM3_Challenges}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TEM_TWIN_WAVE_CACHE=1 AGENT_DEBUG=1
export PYTHONPATH=$MLM3 IMAGES=$MLM3/../EDMORE/vendor/sem-twin/images
mkdir -p runs "$IMAGES"
for g in ${GUIS:-sem tem300 tem200}; do
  unshare -Urnm sh -c 'ip link set lo up; mount -t tmpfs tmpfs "$IMAGES"; exec "$@"' sh python -u -m mlm3.gui_agent "$A" --guis $g --level $L --seed $S --out runs/$N/$g > runs/${N}_$g.log 2>&1
done
