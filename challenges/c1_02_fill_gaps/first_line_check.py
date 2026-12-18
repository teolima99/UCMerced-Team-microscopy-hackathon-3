"""How different is the first line of a scan from the second? Test recordings of the next-frame rule, image scaled to 0-1. Only needs the images:
python first_line_check.py > results/first_line_check.txt"""
import numpy as np
import next_frame as N, next_frame_undated as U

S = [s for s in N.sequences() if s[0] not in N.TUNE]
for name, X in (("June 16-17, 2020", [a for s in S if s[0] == "C" for a in s[2]]), ("2022", [a for s in S if s[0] != "C" for a in s[2]]), *((f"files {k}", [a for s in U.sequences(k, 0) for a in s[2]]) for k in U.NAMES)):
    d = np.array([[np.abs(a[i] - a[i + 1]).mean() for i in (0, 1, 2, len(a) // 2, -3, -2)] for a in X])
    print(f"{name}, {len(X)} frames: mean difference between lines 1 and 2: {d[:, 0].mean():.3f}; 2 and 3: {d[:, 1].mean():.3f}; 3 and 4: {d[:, 2].mean():.3f}; two lines in the middle: {d[:, 3].mean():.3f}; "
          f"last but two and last but one: {d[:, 4].mean():.3f}; last but one and last: {d[:, 5].mean():.3f}; first line off by more than 0.1 in {np.mean(d[:, 0] > .1):.0%} of the frames")
