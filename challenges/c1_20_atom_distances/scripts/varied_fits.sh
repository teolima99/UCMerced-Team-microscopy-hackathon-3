# Spot shapes, noise and line jitter measured on the development images (30 processes). Run from the repository root.
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; cd challenges/c1_20_atom_distances; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; python varied.py fits 30; echo FITS DONE
