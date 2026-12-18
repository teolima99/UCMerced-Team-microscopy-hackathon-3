# Network trained on drawn crystals with varied distances. Run from the repository root, after varied_fits.sh.
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; cd challenges/c1_20_atom_distances; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python varied.py train 14000 2>&1 | grep --line-buffered -E "varied|TRAINED|Error|error"; echo VARIED TRAIN DONE
