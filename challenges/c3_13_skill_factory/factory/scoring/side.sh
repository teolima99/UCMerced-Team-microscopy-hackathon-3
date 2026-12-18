#!/bin/bash
# side.sh FOLDER TASK FIRST N OUT.json: the kit's own evaluate() on one skill folder, one task, a freshly started simulator in its own network namespace.
# SIDE_EXT: folder with kit and simulator (default ext_new = kit 2286959, EDMORE aaf8d5f; ext = the versions of the development). SIDE_PY: another program instead of evaluate()
# The scorer and the skills see neither the home folder nor a network. Same script for the factory's skills, ours and the references.
set -u
W=$HOME/factory
if [ "${SIDE_STAGE:-}" = "" ]; then
  exec env -i SIDE_EXT="${SIDE_EXT:-ext_new}" SIDE_PY="${SIDE_PY:-}" PATH=/usr/bin:/bin HOME="$HOME" XDG_RUNTIME_DIR="/run/user/$(id -u)" SIDE_STAGE=1 systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
    unshare -Urn --kill-child bash "$W/scoring/side.sh" "$@"
fi
ip link set lo up
PY=$(dirname "$(dirname "$(readlink -f "$W/venv/bin/python")")")
F=$(readlink -f "$1"); OUT=$5; R=$(mktemp -d "$W/tmp/side.XXXXXX"); trap 'kill $T 2>/dev/null; rm -rf "$R"' EXIT
B="--die-with-parent --new-session --unshare-user --unshare-pid --unshare-ipc --unshare-uts --cap-drop ALL --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64
 --symlink usr/bin /bin --ro-bind /etc/fonts /etc/fonts --ro-bind $PY /opt/python --ro-bind $W/venv/lib/python3.12/site-packages /opt/site --ro-bind $W/$SIDE_EXT/EDMORE /opt/EDMORE
 --ro-bind $W/$SIDE_EXT/MLM3_Challenges /opt/kit --ro-bind $HOME/.cache/ms-playwright /opt/browsers --proc /proc --dev /dev --tmpfs /tmp --tmpfs /home/twin --clearenv --setenv HOME /home/twin
 --setenv PATH /usr/bin --setenv PLAYWRIGHT_BROWSERS_PATH /opt/browsers --setenv PYTHONDONTWRITEBYTECODE 1 --setenv EDMORE /opt/EDMORE --setenv OMP_NUM_THREADS 1
 --setenv OPENBLAS_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 --setenv NUMBA_NUM_THREADS 1 --setenv NUMBA_CACHE_DIR /tmp"
nice -n 5 bwrap $B --setenv PYTHONPATH /opt/site --chdir /opt/EDMORE/vendor/talos-twin /opt/python/bin/python3.12 -m tem_twin3 --headless --no-workbench < /dev/null > "$R/twin.log" 2>&1 &
T=$!
for i in $(seq 180); do grep -qi "twin ready" "$R/twin.log" && break; sleep 1; done
sleep 2
echo "load at the start $(cut -d" " -f1-3 /proc/loadavg)" >> "$OUT.log"
# the folder of the skills and its neighbour `skills` (the references use our helper file there)
nice -n 5 bwrap $B --setenv PYTHONPATH /opt/site:/opt/kit --ro-bind "$(dirname "$F")" /set --ro-bind "$W/scoring" /scoring /opt/python/bin/python3.12 "/scoring/${SIDE_PY:-evaluate.py}" "/set/$(basename "$F")" "$2" "$3" "$4" > "$OUT.part" 2>> "$OUT.log" < /dev/null && mv -n "$OUT.part" "$OUT"
echo "load at the end $(cut -d" " -f1-3 /proc/loadavg)" >> "$OUT.log"
G=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
echo "memory peak $(( $(cat $G/memory.peak 2>/dev/null || echo 0) / 1048576 )) MB, killed $(grep -w oom_kill $G/memory.events)" >> "$OUT.log"
[ "$(grep -w oom_kill $G/memory.events | cut -d" " -f2)" = 0 ] || { echo killed > "$OUT.oom"; mv "$OUT" "$OUT.invalid"; }
exit 0
