"""SupCon positives: with cameras, a crop of the same species from the same camera is no positive."""

from __future__ import annotations

import torch

from iwildcam.contrastive import supcon


def test_supcon_camera_rule_changes_positives():
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    y = torch.tensor([0, 0, 0, 1])
    cam = torch.tensor([5, 5, 7, 5])
    assert supcon(z, y, 0.1) < supcon(z, y, 0.1, cam)
    assert torch.isclose(supcon(z, y, 0.1), supcon(z, y, 0.1, torch.arange(4)))
