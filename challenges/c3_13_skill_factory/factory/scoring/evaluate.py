"""FOLDER TASK FIRST N: the kit's unchanged evaluate(); JSON on stdout, whatever the skills print goes to the log"""
import json, sys
real, sys.stdout = sys.stdout, sys.stderr
from mlm3 import skills as S
r = S.evaluate(sys.argv[1], range(int(sys.argv[3]), int(sys.argv[3]) + int(sys.argv[4])), [sys.argv[2]], log=lambda *a: print(*a, file=sys.stderr, flush=True))
print(json.dumps(r["tasks"][sys.argv[2]], default=float), file=real, flush=True)
