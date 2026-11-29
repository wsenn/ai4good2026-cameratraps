"""Model C queue: at most 2 runs at once. Phase A picks cb_beta on official_ood val (seed 0)."""
import json, os, subprocess, sys, time
from pathlib import Path
R = Path("/zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC")
PY = "/zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python"
env = dict(os.environ, WANDB_MODE="offline")
def run_all(jobs):
    jobs, live = list(jobs), []
    while jobs or live:
        live = [p for p in live if p.poll() is None]
        while jobs and len(live) < 2:
            cfg, split, seed = jobs.pop(0)
            log = R / f"run/logs/{Path(cfg).stem}_{split}_s{seed}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            print(time.strftime("%H:%M"), "start", log.name, flush=True)
            live.append(subprocess.Popen([PY, "-m", "iwildcam.train", "--config", cfg, "--split", split,
                         "--seed", str(seed)], cwd=R, env=env, stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
        time.sleep(30)
def val(cfgname, split, seed):
    for r in map(json.loads, open(R / "results/runs.jsonl")):
        c = r["config"]
        if r["split"] == split and r["seed"] == seed and c.get("cb_beta") == float(cfgname.split("_b")[1])            and bool((c.get("swad") or {}).get("enabled")) == cfgname.startswith("swad"):
            return r["val_macro_f1_present"]
C = "configs/modelC/"
run_all([(C+"swad_b0.99.yaml", "official_ood", 0), (C+"swad_b0.999.yaml", "official_ood", 0),
         (C+"swad_b0.99.yaml", "random_burst", 0), (C+"swad_b0.999.yaml", "random_burst", 0)])
v = {b: val(f"swad_b{b}", "official_ood", 0) for b in ("0.99", "0.999")}
b = max(v, key=lambda k: v[k] or -1)
print("val official_ood seed0:", v, "-> beta", b, flush=True)
jobs = []
for s in (1, 2):
    jobs += [(C+f"swad_b{b}.yaml", sp, s) for sp in ("official_ood", "random_burst")]
for s in (0, 1):
    jobs += [(C+f"ctrl_b{b}.yaml", sp, s) for sp in ("official_ood", "random_burst")]
run_all(jobs)
print(time.strftime("%H:%M"), "all done", flush=True)
