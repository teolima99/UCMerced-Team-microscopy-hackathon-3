# Two seeds trained at the same time on one GPU. Run from the repository root.
export OUT="${OUT:-$PWD/outputs/1.2}"; mkdir -p "$OUT"
cd challenges/c1_02_fill_gaps
python3 train.py 26 0 32 > "$OUT/train_s0.log" 2>&1 &
python3 train.py 26 1 32 > "$OUT/train_s1.log" 2>&1 &
wait
tail -n 6 "$OUT/train_s0.log" "$OUT/train_s1.log"
