"""Standard setup (team, 27 Nov): reference.yaml = ResNet50, 448 px, seed 2. Model C ladder on crops, both splits."""
import os, subprocess, sys, time
from pathlib import Path
import yaml
R = Path("/zfs/ai4good/groups/camera-traps/groupB/wisenn/modelC")
PY = "/zfs/ai4good/groups/camera-traps/groupB/ai4good2026-cameratraps/.venv/bin/python"
PAR = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SEED = 2
base = yaml.safe_load((R / "configs/reference.yaml").read_text())
base.update(seed=SEED, crops="crops_s448", ckpt_dir=str(R / "ckpt_std"))
swad = dict(enabled=True, checkpoint_steps=400, n_converge=3, n_tolerance=6,
            tolerance_ratio=0.3, bn_update_steps=2000)   # batch 32: 4x the steps of the batch-128 setting
steps = {
    "crops": dict(cb_beta=0.0),                                   # beta 0 = plain cross entropy
    "crops_ra_cb": dict(cb_beta=0.999, randaugment=[2, 9]),
    "modelC": dict(cb_beta=0.999, randaugment=[2, 9], swad=swad),
}
(R / "configs/std").mkdir(exist_ok=True); (R / "run/std").mkdir(parents=True, exist_ok=True)
for name, extra in steps.items():
    (R / f"configs/std/{name}.yaml").write_text(yaml.safe_dump(dict(base, **extra)))
jobs = [(n, s) for n in ("modelC", "crops_ra_cb", "crops") for s in ("official_ood", "random_burst")]
def free_mb():
    return 46068 - int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.split()[0])
live = []
while jobs or live:
    live = [p for p in live if p.poll() is None]
    if jobs and len(live) < PAR and free_mb() > 15000:
        n, s = jobs.pop(0)
        log = R / f"run/std/{n}_{s}.log"
        print(time.strftime("%d %H:%M"), "start", log.name, flush=True)
        live.append(subprocess.Popen([PY, "-m", "iwildcam.train", "--config", f"configs/std/{n}.yaml",
                    "--split", s, "--seed", str(SEED)], cwd=R, env=dict(os.environ, WANDB_MODE="offline"),
                    stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
        time.sleep(240)
    else:
        time.sleep(30)
print(time.strftime("%d %H:%M"), "all done", flush=True)
