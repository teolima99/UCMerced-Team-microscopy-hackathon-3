# The varied network judged as the others: validation images, then pushed columns. Run from the repository root, after varied.sh.
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; cd challenges/c1_20_atom_distances; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evaluate.py varied val 150 30; python distances.py val varied; python planted.py 24 30 varied learned three; echo VARIED EVAL DONE
