"""Queue of standard-setup runs. Usage: seeds_driver.py <parallel> <name>:<split>:<seed> ...  (name = configs/std/<name>.yaml)
Counts every training run of this user, so a restart of the queue keeps the limit."""
import os, subprocess, sys, time
from pathlib import Path
R = Path("/zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC")
PY = "/zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python"
PAR = int(sys.argv[1]); jobs = [j.split(":") for j in sys.argv[2:]]
def out(*c): return subprocess.run(c, capture_output=True, text=True).stdout.split()
def free_mb(): return 46068 - int(out("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")[0])
def live():   # main processes only: the data loader workers are children with the same command line
    rows = [l.split(None, 2) for l in subprocess.run(["ps", "-u", os.environ["USER"], "-o", "pid=,ppid=,args="],
            capture_output=True, text=True).stdout.splitlines() if "iwildcam.train --config" in l]
    pids = {r[0] for r in rows}
    return sum(r[1] not in pids for r in rows)
while jobs:
    if live() < PAR and free_mb() > 15000:
        n, s, seed = jobs.pop(0); log = R / f"run/std/{n}_{s}_seed{seed}.log"
        print(time.strftime("%d %H:%M"), "start", log.name, flush=True)
        subprocess.Popen([PY, "-m", "iwildcam.train", "--config", f"configs/std/{n}.yaml", "--split", s, "--seed", seed],
                         cwd=R, env=dict(os.environ, WANDB_MODE="offline"), stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        time.sleep(240)
    else:
        time.sleep(60)
print(time.strftime("%d %H:%M"), "queue empty", flush=True)
