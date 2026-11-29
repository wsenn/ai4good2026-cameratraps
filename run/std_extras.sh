#!/bin/bash
# CPU only. fp32 for both splits in parallel, then int8, then the 1-thread benchmark on one pinned core, then scores.
cd /zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC
PY=/zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python
export CUDA_VISIBLE_DEVICES=''
for mode in fp32 int8; do
  for sp in official_ood random_burst; do $PY run/std_extras.py infer $sp $mode 2>&1 | grep -v -i warn & done; wait
done
taskset -c 120 $PY run/std_extras.py bench 2>&1 | grep -v -i warn
$PY run/std_extras.py score 2>&1 | grep -v -i warn
echo ALL DONE $(date '+%d %H:%M')
