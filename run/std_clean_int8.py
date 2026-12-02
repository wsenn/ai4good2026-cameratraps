"""Model C in fp32 and int8 (CPU predictions of run/std_extras) scored like run/std_clean.py. Writes run/std_clean_int8.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "run")
from std_clean import MULTI, scores
out = {}
for split in ("official_ood", "random_burst"):
    multi = pd.read_csv(MULTI[split])["burst_id"].to_numpy()
    for mode in ("fp32", "int8"):
        d = np.load(f"run/std_extras/{split}-{mode}.npz", allow_pickle=True)
        out[f"{mode}|{split}"] = r = scores(d["p"].astype(np.float64), d["y"], d["burst"], d["has_box"].astype(float), multi)
        print(mode, split, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
Path("run/std_clean_int8.json").write_text(json.dumps(out, indent=1))
