import numpy as np
import pytest

from run.std_clean import scores


def test_burst_scores_exclude_mixed_labels_only_from_clean_metrics():
    labels = np.array([0, 0, 1, 1, 0, 1])
    bursts = np.array(["a", "a", "b", "b", "c", "c"])
    boxes = np.array([True, False, False, False, True, True])
    probabilities = np.array([
        [0.6, 0.4], [0.1, 0.9],
        [0.6, 0.4], [0.1, 0.9],
        [0.1, 0.9], [0.1, 0.9],
    ])

    result = scores(probabilities, labels, bursts, boxes)

    assert result["n_frames"] == 6
    assert result["n_frames_clean"] == 4
    assert result["n_bursts"] == 3
    assert result["n_bursts_clean"] == 2
    assert result["clean_frame_single"] == 0.5
    assert result["clean_frame_burst"] == 1.0
    assert result["clean_perburst"] == 1.0
    assert result["full_frame_burst"] == pytest.approx((4 / 5 + 6 / 7) / 2)
    assert result["full_perburst"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("split", ["official_ood", "random_burst"])
def test_scoring_requires_all_test_images_in_metadata_order(split):
    from run.std_clean import check_test_ids, expected_test_ids

    ids = expected_test_ids(split)
    check_test_ids(split, ids.copy())
    for invalid in (ids[1:], ids[::-1], np.repeat(ids[:1], len(ids))):
        with pytest.raises(ValueError, match="test image IDs"):
            check_test_ids(split, invalid)


def test_reference_loss_and_class_balanced_ablation():
    from iwildcam.train import classification_loss
    from iwildcam.train_utils import load_config

    labels = np.array([0, 0, 1])
    reference = load_config("configs/reference.yaml", {})
    balanced = load_config("configs/std/cb_alone.yaml", {})
    assert classification_loss(reference, labels, 2, "cpu").weight is None
    loss = classification_loss(balanced, labels, 2, "cpu")
    assert loss.weight[1] / loss.weight[0] == pytest.approx(1.999)
