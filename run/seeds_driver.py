"""Model C (configs/std/modelC.yaml) with more seeds, both splits. Usage: seeds_driver.py <parallel> <seed> [<seed> ...]"""
import os, subprocess, sys, time
from pathlib import Path
R = Path("/zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC")
PY = "/zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python"
PAR = int(sys.argv[1]); jobs = [(s, int(seed)) for seed in sys.argv[2:] for s in ("official_ood", "random_burst")]
def free_mb():
    return 46068 - int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.split()[0])
live = []
while jobs or live:
    live = [p for p in live if p.poll() is None]
    if jobs and len(live) < PAR and free_mb() > 15000:
        s, seed = jobs.pop(0); log = R / f"run/std/modelC_{s}_seed{seed}.log"
        print(time.strftime("%d %H:%M"), "start", log.name, flush=True)
        live.append(subprocess.Popen([PY, "-m", "iwildcam.train", "--config", "configs/std/modelC.yaml", "--split", s,
                    "--seed", str(seed)], cwd=R, env=dict(os.environ, WANDB_MODE="offline"),
                    stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
        time.sleep(240)
    else:
        time.sleep(30)
print(time.strftime("%d %H:%M"), "all done", flush=True)
