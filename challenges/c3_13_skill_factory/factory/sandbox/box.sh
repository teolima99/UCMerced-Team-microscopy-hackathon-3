#!/bin/bash
# box.sh: one job of the factory. JSON request on stdin, one JSON answer on stdout. Called by loop.py over ssh.
#   1. a memory / process limit for everything (systemd scope)
#   2. a new user + network namespace: only a loopback, no route out
#   3. the simulator in its own bubblewrap sandbox (no home, no workbench: that page can execute Python)
#   4. bench.py (ours, trusted) prepares and checks with the kit; the model's code runs only in child.py, in a second sandbox
set -u
W=$HOME/factory
if [ "${BOX_STAGE:-}" = "" ]; then
  V=${1:-ext}                       # folder with kit and simulator: ext (kit 0a7f657, EDMORE 2a342b2) or ext_new (2286959, aaf8d5f)
  case "$V" in ext|ext_new) ;; *) exit 9;; esac
  # a job left over from a lost connection (ours, same name) is ended first
  XDG_RUNTIME_DIR="/run/user/$(id -u)" systemctl --user stop factory-loop.scope 2>/dev/null
  exec env -i BOX_EXT="$V" PATH=/usr/bin:/bin HOME="$HOME" XDG_RUNTIME_DIR="/run/user/$(id -u)" BOX_STAGE=1 BOX_NO_TWIN="${BOX_NO_TWIN:-}" \
    systemd-run --user --scope -q --collect --unit=factory-loop -p MemoryMax=16G -p MemorySwapMax=0 -p TasksMax=600 -p CPUQuota=400% \
    unshare -Urn --kill-child bash "$W/sandbox/box.sh"
fi
ip link set lo up
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export EDMORE=$W/$BOX_EXT/EDMORE MLM3_CHALLENGES=$W/$BOX_EXT/MLM3_Challenges
PY=$(dirname "$(dirname "$(readlink -f "$W/venv/bin/python")")")
R=$(mktemp -d "$W/tmp/job.XXXXXX")
trap 'kill $T 2>/dev/null; rm -rf "$R"' EXIT
T=
if [ -z "$BOX_NO_TWIN" ]; then
  nice -n 5 bwrap --die-with-parent --new-session --unshare-user --unshare-pid --unshare-ipc --unshare-uts --cap-drop ALL \
    --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --ro-bind /etc/fonts /etc/fonts \
    --ro-bind "$PY" /opt/python --ro-bind "$W/venv/lib/python3.12/site-packages" /opt/site --ro-bind "$EDMORE" /opt/EDMORE \
    --ro-bind "$HOME/.cache/ms-playwright" /opt/browsers --proc /proc --dev /dev --tmpfs /tmp --tmpfs /home/twin --clearenv \
    --setenv HOME /home/twin --setenv PATH /usr/bin --setenv PYTHONPATH /opt/site --setenv PLAYWRIGHT_BROWSERS_PATH /opt/browsers \
    --setenv PYTHONDONTWRITEBYTECODE 1 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --setenv NUMBA_NUM_THREADS 1 \
    --setenv NUMBA_CACHE_DIR /tmp --chdir /opt/EDMORE/vendor/talos-twin \
    /opt/python/bin/python3.12 -m tem_twin3 --headless --no-workbench < /dev/null > "$R/twin.log" 2>&1 &
  T=$!
  for i in $(seq 180); do grep -qi "twin ready" "$R/twin.log" && break; kill -0 $T 2>/dev/null || break; sleep 1; done
  if ! grep -qi "twin ready" "$R/twin.log"; then
    "$W/venv/bin/python" -c 'import json,sys; print(json.dumps({"infra": "simulator did not start", "log": open(sys.argv[1]).read()[-3000:]}))' "$R/twin.log"
    exit 0
  fi
  sleep 2
fi
nice -n 5 "$W/venv/bin/python" "$W/sandbox/bench.py" "$R" "$PY" "$W"
