"""Idea A queue: cameras x pictures-per-camera grid, 3 seeds, fixed number of training samples seen."""
import os, subprocess, sys, time
from pathlib import Path
import yaml
R = Path("/zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC")
PY = "/zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python"
PAR = int(sys.argv[1]) if len(sys.argv) > 1 else 3
KS, MS, SEEN = (12, 24, 48), (200, 400, 800), 96000
base = yaml.safe_load((R / "configs/modelC/ctrl_b0.999.yaml").read_text())
(R / "configs/camcount").mkdir(exist_ok=True); (R / "run/camcount").mkdir(exist_ok=True)
cells = sorted(((k, m) for k in KS for m in MS), key=lambda c: (c[0] * c[1] != 9600, c[0] * c[1]))
for k, m in cells:
    cfg = dict(base, ckpt_dir=None, epochs=max(1, -(-SEEN // (k * m))),
               train_subset={"cameras": k, "per_camera": m, "pool_min": 800})
    (R / f"configs/camcount/k{k}_m{m}.yaml").write_text(yaml.safe_dump(cfg))
jobs = [(k, m, s) for s in (0, 1, 2) for k, m in cells]
def free_mb():
    return 46068 - int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.split()[0])
live = []
while jobs or live:
    live = [p for p in live if p.poll() is None]
    if jobs and len(live) < PAR and free_mb() > 7000:
        k, m, s = jobs.pop(0)
        log = R / f"run/camcount/k{k}_m{m}_s{s}.log"
        print(time.strftime("%d %H:%M"), "start", log.name, flush=True)
        live.append(subprocess.Popen([PY, "-m", "iwildcam.train", "--config", f"configs/camcount/k{k}_m{m}.yaml",
                    "--split", "official_ood", "--seed", str(s)], cwd=R, env=dict(os.environ, WANDB_MODE="offline"),
                    stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
        time.sleep(60)
    else:
        time.sleep(20)
print(time.strftime("%d %H:%M"), "all done", flush=True)
