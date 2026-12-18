# Data, then the network trained on the one crystal, then its scores. Run from the repository root. VENV: environment to use (default venv325, if present).
[ -f "${VENV:-venv325}/bin/activate" ] && . "${VENV:-venv325}/bin/activate"; pip install -q pillow scipy gdown 2>&1 | tail -1
mkdir -p data/1.20/set outputs/1.20; cd data/1.20
[ -d set/datasets_In2Se3/N1000_clean10_low0_high90 ] || { gdown -q --folder 1wsxEU55OP1QJIsK5rneBGxkC72Rs1HbX; python -c "import zipfile,glob; zipfile.ZipFile(glob.glob('**/datasets_In2Se3.zip', recursive=True)[0]).extractall('set')"; }
ls set/datasets_In2Se3; cd ../../challenges/c1_20_atom_distances; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python learn.py 10000 2>&1 | grep --line-buffered -E "unet|TRAINED|Error|error"
W=$(nproc); for p in dev val; do python evaluate.py learned $p 80 $W; python distances.py $p learned; done
python planted.py 24 $W learned three; echo LEARN120 DONE
