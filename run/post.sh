#!/bin/bash
# After the queue: inference for calibration, gap split on all Model C / control runs, summary table.
cd /zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC
while pgrep -f run/driver.py >/dev/null; do sleep 120; done
PY=/zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python
C=configs/modelC; args=""
for a in swad ctrl; do for s in 0 1 2; do for sp in official_ood random_burst; do args="$args $C/${a}_b0.999.yaml:$sp:$s"; done; done; done
WANDB_MODE=offline $PY run/lp.py $args > run/lp2.log 2>&1
$PY run/summary.py > run/summary.md 2>&1
$PY - > run/models3.json <<PYEOF
import json, sys
sys.path.insert(0, ".")
from iwildcam.train_utils import load_config, run_name
from pathlib import Path
out = []
for a, lab in (("swad", "Model C (SWAD)"), ("ctrl", "control (no SWAD)")):
    for s in (0, 1, 2):
        f = {sp: Path("lp") / (run_name(load_config(f"configs/modelC/{a}_b0.999.yaml", {"split": sp, "seed": s})) + ".npz") for sp in ("random_burst", "official_ood")}
        if all(p.exists() for p in f.values()):
            out.append({"name": lab, "seed": s, "id": str(f["random_burst"].resolve()), "ood": str(f["official_ood"].resolve())})
print(json.dumps(out))
PYEOF
A=/zfs/ai4good/groups/camera-traps/groupB/wisenn/analysis/2026-11-17-gap-split
cp run/models3.json $A/models3.json
cd /zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps
$PY $A/gap.py $A/models3.json > $A/gap3.log 2>&1
$PY $A/tables.py $A/models3_out.json > $A/tables3.md 2>&1
echo POST DONE >> /zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC/run/driver.log
