"""What `iwildcam/burstpost.py` promises about its burst weights, on made-up frames.

    uv run --extra dev python -m pytest tests/test_burstpost.py -q
"""

from __future__ import annotations

import numpy as np

from iwildcam.burstpost import burst_mean, repeat_counts


def test_burst_mean_weights_and_fallback():
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    inv = np.array([0, 0, 1, 1])
    w = np.array([1.0, 3.0, 0.0, 0.0])
    q = burst_mean(p, inv, w)
    assert np.allclose(q[0], (0.25 * p[0] + 0.75 * p[1]))
    assert np.allclose(q[1], p[2] + p[3])


def test_repeat_counts_same_box_counts_once():
    xywh = np.array([[0.1, 0.1, 0.2, 0.2]] * 3 + [[0.6, 0.6, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2]])
    inv = np.array([0, 0, 0, 0, 1])
    box = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    n = repeat_counts(xywh, inv, box)
    assert n.tolist() == [3, 3, 3, 1, 1]
    w = box / n
    assert np.isclose(w[:3].sum(), 1.0) and w[3] == 1.0


def test_original_and_mirrored_scores_are_distinct(tmp_path, monkeypatch):
    import sys

    import pandas as pd

    from iwildcam import burstpost
    from iwildcam.data import Task

    df = pd.DataFrame({
        "image_id": ["a", "b"], "burst_id": [0, 1], "y": [0, 1],
        "file_name": ["crops/a.jpg", "crops/b.jpg"],
    })
    task = Task(df=df, empty=pd.DataFrame(), classes=["a", "b"], image_dir=tmp_path)
    fold = {k: np.arange(2) for k in ("train", "val", "test")}
    probs = {}
    for part in ("val", "test"):
        probs[part] = np.log([[0.6, 0.4], [0.4, 0.6]])
        probs[part + "_flip"] = np.log([[0.1, 0.9], [0.9, 0.1]])
    crops = tmp_path / "crops"
    crops.mkdir()
    (crops / "index.csv").write_text(
        "image_id,rank,x,y,w,h,conf\na,0,0,0,1,1,0.9\nb,0,0,0,1,1,0.9\n"
    )
    cfg = {"split": "official_ood", "crops": "crops"}
    monkeypatch.setattr(burstpost, "DATA", tmp_path)
    monkeypatch.setattr(burstpost, "RESULTS", tmp_path)
    monkeypatch.setattr(burstpost, "cached_log_probs", lambda *args: (cfg, task, fold, probs))
    for args, suffix, expected in [([], "", 0.0), (["--no-flip"], "-no-flip", 1.0), (["--alpha", "0.5"], "-a0.5", 0.0)]:
        monkeypatch.setattr(sys, "argv", ["burstpost", "--config", "test.yaml", *args])
        burstpost.main()
        path = tmp_path / "burstpost" / f"test-official_ood{suffix}" / "scores.csv"
        table = pd.read_csv(path).set_index("method")
        assert table.loc["equal-weight burst averaging", "full_over_frames"] == expected
