"""Model C vs control table: per seed, mean, sd. Use optional shared run records for missing controls."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    B = 0.999
    mine = [json.loads(line) for line in open("results/runs.jsonl")]
    shared_file = Path("results/shared_runs.jsonl")
    shared = (
        [json.loads(line) for line in shared_file.read_text().splitlines()] if shared_file.exists() else []
    )

    def get(swad, split, seed):
        for r in reversed(mine):
            c = r["config"]
            if (
                c.get("cb_beta") == B
                and bool((c.get("swad") or {}).get("enabled")) == swad
                and r["split"] == split
                and r["seed"] == seed
                and r["model"] == "resnet18"
                and not c.get("train_subset")
            ):
                return r, "modelC"
        if not swad:
            for r in reversed(shared):
                c = r["config"]
                if (
                    r["model"] == "resnet18"
                    and c.get("crops") == "crops_s224_conf02"
                    and c.get("cb_beta") == B
                    and c.get("randaugment") == [2, 9]
                    and not c.get("bg_swap")
                    and r["split"] == split
                    and r["seed"] == seed
                ):
                    return r, "shared"
        return None, None

    print("| arm | seed | ID F1 | OOD F1 | gap | val OOD | source |\n|---|---|---|---|---|---|---|")
    for swad, lab in ((True, "Model C (SWAD)"), (False, "control (no SWAD)")):
        v = []
        for s in (0, 1, 2):
            i, src = get(swad, "random_burst", s)
            o, _ = get(swad, "official_ood", s)
            if i and o:
                v.append((i["test_macro_f1_present"], o["test_macro_f1_present"]))
                print(
                    f"| {lab} | {s} | {v[-1][0]:.3f} | {v[-1][1]:.3f} | {v[-1][0] - v[-1][1]:.3f} | {o['val_macro_f1_present']:.3f} | {src} |"
                )
        if v:
            a = np.array(v)
            print(
                f"| {lab} | mean ± sd (n={len(v)}) | {a[:, 0].mean():.3f} ± {a[:, 0].std(ddof=1) if len(v) > 1 else 0:.3f} | "
                f"{a[:, 1].mean():.3f} ± {a[:, 1].std(ddof=1) if len(v) > 1 else 0:.3f} | {(a[:, 0] - a[:, 1]).mean():.3f} | | |"
            )


if __name__ == "__main__":
    main()
