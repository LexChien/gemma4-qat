#!/bin/bash
# M14 option D runner (board). One heavy job at a time; waits if an ALife/cell_sim/csdn job is running; tegrastats sampled.
# usage: tools/m14/m14_run.sh <tag> [m14_optd_train.py args...]     (from ~/gemma4-qat)
# Author: Gemma4-QAT (GrokBot executor), 2026-12-02
set -u; cd ~/gemma4-qat; TAG=$1; shift; OUT=results/m14/$TAG; mkdir -p results/m14 logs/m14
for i in $(seq 1 120); do
  busy=$(pgrep -af 'cell_sim|alife|ALife|csdn|m14_optd_train|gemma4-qat/bin/gemma' | grep -v -e pgrep -e m14_run.sh || true)
  [ -z "$busy" ] && break; echo "$(date '+%F %T') busy, waiting: $busy"; sleep 30
done
[ -n "${busy:-}" ] && { echo "still busy after 60 min; not starting"; exit 4; }
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); echo "$(date '+%F %T') start $TAG MemAvailable ${avail}MB"
[ "$avail" -lt 2500 ] && { echo "MemAvailable ${avail}MB < 2500MB; not starting"; exit 5; }
tegrastats --interval 500 --logfile logs/m14/$TAG.tegrastats.txt & TG=$!
export PYTHONNOUSERSITE=1
# fixed glibc mmap threshold: large pread buffers always come from mmap and are returned to the OS (stops heap RSS creep)
export MALLOC_MMAP_THRESHOLD_=1048576
SCRIPT=${M14_SCRIPT:-tools/m14/m14_optd_train.py}
nice -n 10 venv/bin/python -u $SCRIPT --out $OUT "$@" > logs/m14/$TAG.log 2> logs/m14/$TAG.stderr.txt; rc=$?
kill $TG 2>/dev/null; wait $TG 2>/dev/null
echo "$(date '+%F %T') end $TAG rc=$rc"; echo "rc=$rc" >> logs/m14/$TAG.log
exit $rc
