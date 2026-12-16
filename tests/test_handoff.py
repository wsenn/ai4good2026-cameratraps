import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from iwildcam import cli, posthoc


def test_swad_pilot_rejects_crop_configuration_before_reuse(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["swad", "--config", "configs/std/modelC.yaml", "--log-dir", ""])
    monkeypatch.setattr(cli, "find_result", lambda *args: {"test_macro_f1_present": 0.5})
    with pytest.raises(SystemExit) as error:
        cli.train_cli(None, trainer="pilots.swad", checkpoints=False)
    assert error.value.code == 2


def test_fusion_uses_requested_seed_for_both_models(monkeypatch):
    observed = []
    task = SimpleNamespace(y=np.array([0]), df=pd.DataFrame({"seq_id": [0], "burst_id": [0]}))

    class LoadedBoth(Exception):
        pass

    def load(config, split, alpha, folder, seed=None, batch_size=128):
        observed.append((config, seed))
        if len(observed) == 2:
            raise LoadedBoth
        return {"split": "official_ood", "seed": seed}, task, {"val": [0], "test": [0]}, {}

    monkeypatch.setattr(posthoc, "cached_log_probs", load)
    monkeypatch.setattr(sys, "argv", ["posthoc", "--config", "crop", "--full-config", "full", "--seed", "2"])
    with pytest.raises(LoadedBoth):
        posthoc.main()
    assert observed == [("crop", 2), ("full", 2)]


def test_trainers_do_not_share_cached_results(tmp_path, monkeypatch):
    from iwildcam import train_utils

    for module in (train_utils, cli):
        monkeypatch.setattr(module, "JSONL", tmp_path / "runs.jsonl")
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    cfg = {"seed": 2, "split": "official_ood", "model": "resnet50"}
    cli.run_one(cfg, lambda _: {"score": 1}, "edge.train")
    assert cli.run_one(cfg, lambda _: {"score": 2}, "train")["score"] == 2
    assert cli.run_one(cfg, lambda _: {"score": 3}, "edge.train")["score"] == 1
