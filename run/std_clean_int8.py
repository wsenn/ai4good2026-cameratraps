"""Model C in fp32 and int8 (CPU predictions of run/std_extras) scored like run/std_clean.py. Writes run/std_clean_int8.json."""

import argparse
import json
from pathlib import Path

import numpy as np

from run.std_clean import check_test_ids, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    out = {}
    for split in ("official_ood", "random_burst"):
        for mode in ("fp32", "int8"):
            d = np.load(f"run/std_extras/{split}-{mode}.npz", allow_pickle=True)
            check_test_ids(split, d["image_id"])
            out[f"{mode}|{split}"] = r = scores(
                d["p"].astype(np.float64), d["y"], d["burst"], d["has_box"].astype(float)
            )
            print(
                mode,
                split,
                {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()},
                flush=True,
            )
    Path("run/std_clean_int8.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
