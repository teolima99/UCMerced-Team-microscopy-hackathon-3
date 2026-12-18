"""python tune_baseline.py VALIDATION.csv -> results/tuned_gate.json
The kit's gate with its two free numbers chosen on validation: most accepted scenes while at most 5 % of the accepted are wrong; then fewest frames."""
import json, sys
import pandas as pd
from table import summary

d = pd.read_csv(sys.argv[1], low_memory=False)
s = summary(d[d.method.str.startswith("gate") | (d.method == "kit gate")])
s = s[s.wrong_acc <= 0.05].sort_values(["accepted", "frames"], ascending=[False, True])
print(s[["method", "accepted", "wrong_acc", "cover_acc", "frames"]].head(6).to_string(index=False))
json.dump({"method": s.method.iloc[0]}, open("results/tuned_gate.json", "w"))
