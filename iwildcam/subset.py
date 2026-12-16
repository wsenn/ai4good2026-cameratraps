"""Camera-count experiment: keep `cameras` cameras x `per_camera` crop rows of the train part.

Pool = train cameras with at least `pool_min` rows. For one seed the camera sets are nested
(12 in 24 in 48) and the rows of one camera are nested (200 in 400 in 800). Rows are taken
burst by burst (whole bursts in random order, the last one cut), so near-duplicate frames
stay together.
"""
import numpy as np


def subset_train(task, train_idx, cameras, per_camera, pool_min, seed):
    cam = task.camera[train_idx]
    burst = task.df[task.burst_col].to_numpy()[train_idx]
    ids, counts = np.unique(cam, return_counts=True)
    pool = ids[counts >= pool_min]
    chosen = np.random.default_rng(1000 + seed).permutation(pool)[:cameras]
    keep = []
    for c in chosen:
        rows = np.flatnonzero(cam == c)
        order = np.random.default_rng([1000 + seed, int(c)]).permutation(np.unique(burst[rows]))
        rank = {b: i for i, b in enumerate(order)}
        rows = rows[np.argsort([rank[b] for b in burst[rows]], kind="stable")]
        keep.append(rows[:per_camera])
    out = np.sort(train_idx[np.concatenate(keep)])
    print(f"train_subset: {len(chosen)} cameras x {per_camera} rows = {len(out):,} rows, "
          f"{len(np.unique(task.y[out]))} species", flush=True)
    return out
