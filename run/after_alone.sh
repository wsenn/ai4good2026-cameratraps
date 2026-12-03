#!/bin/sh
# Starts the combined runs and seed 3 after the queue of the alone runs ends.
cd /zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC
while pgrep -u "$USER" -f "seeds_drive[r].py 3 cb_alone" > /dev/null; do sleep 120; done
exec /zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python run/seeds_driver.py 3 modelC_supcon:official_ood:2 modelC_supcon:random_burst:2 modelC:official_ood:3 modelC:random_burst:3
