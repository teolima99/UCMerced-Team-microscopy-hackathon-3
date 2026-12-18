#!/bin/sh
# Predictions for the blind test, in the organisers' format.
#   sh predict_blind.sh PACKAGE [OUT.csv] [SCANS_SUBFOLDER]
# PACKAGE: the extracted blind-test package (or the practice kit). SCANS_SUBFOLDER: default data/blind_test.
# Python: $PY if set (example: PY="sh /path/to/kit/setup_env.sh python"), else the package's own environment when it is set up
# (torch added as in requirements.txt of this folder), else python3. The threshold is read from tau.txt.
# LIMIT=3 in front runs the first 3 scans only; WORKERS=4 (default) scans at a time, the result does not depend on it.
# Exit code: 0 all scans predicted and format checked, 3 some scan failed (named in OUT.csv.failed.txt), 4 format check failed,
# 5 heights not in nm, inverted or mirrored (heights.py): nothing written. CHECK=0 in front writes the file all the same.
set -eu
HERE=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
[ -f "$1/code/evaluation/blind_submit.py" ] || { echo "$1 is not an extracted package: code/evaluation/blind_submit.py is missing" >&2; exit 2; }
PKG=$(CDPATH= cd "$1" && pwd -P)
OUT=${2:-$HERE/predictions.csv}
case "$OUT" in /*) ;; *) OUT=$(pwd -P)/$OUT ;; esac
if [ -n "${PY:-}" ]; then :; elif [ -f "$PKG/.afm-runtime/ready" ]; then PY="sh setup_env.sh python"; else PY=python3; fi
cd "$PKG"
code=0
OMP_NUM_THREADS=1 $PY "$HERE/predict_blind.py" --scans "${3:-data/blind_test}" --out "$OUT" --tau "$(cat "$HERE/tau.txt")" \
    --limit "${LIMIT:-0}" --workers "${WORKERS:-4}" --check "${CHECK:-1}" || code=$?
case $code in 0|3|4) sha256sum "$OUT" ;; *) echo "Stopped before writing $OUT (exit code $code)" >&2 ;; esac
exit $code
