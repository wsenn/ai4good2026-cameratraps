# Reproduce the ResNet18 diagnostics

Run the commands from the repository root. Use the prepared full frames in `data/images_h224/` and the MegaDetector v3 index in `data/crops_s448/index.csv`.
Set `IWILDCAM_DATA_ROOT` to their parent directory if you keep both folders elsewhere.
The scripts use all animal boxes with confidence at least 0.6 and exclude frames without boxes.

## Camera probe

```sh
OMP_NUM_THREADS=2 python -m diagnostics.probe
```

The probe selects 14,607 `official_ood` validation frames from Reconyx HC500, Reconyx RM45, and Panthera V4 cameras.
Detections leave 13,086 frames from 31 cameras.
The probe uses 512 features from the frozen ImageNet ResNet18 without PCA.
Each split assigns half of each camera's bursts to fit the scaler and logistic regression with `C=0.1`.
The other bursts measure balanced accuracy.
The reported means over split seeds 1 through 5 were 66.3% for background only and 35.5% for animals only.

## Test masking

Replace the example paths with the full-frame ResNet18 baseline checkpoints from the 10-epoch runs.
Pass each split's checkpoints in seed order 0, 1, 2.

```sh
python -m diagnostics.masking --split random_burst --checkpoints id0.pt id1.pt id2.pt
python -m diagnostics.masking --split official_ood --checkpoints ood0.pt ood1.pt ood2.pt
```

Each command prints per-seed and mean `f1_box` for full frames, animals only, and background only.
This metric averages frame-level F1 over species present in the detected test frames.
Expect 20,483 frames for `random_burst` and 23,583 for `official_ood`.
Both masking tests replace hidden pixels with the rounded ImageNet mean color before resizing.

## Grad-CAM

```sh
python -m diagnostics.gradcam --checkpoint ood0.pt
```

Use the `official_ood` seed 0 baseline on all 13,130 detected validation frames, without the camera-type filter.
The script measures the predicted class's Grad-CAM share inside the union of boxes for each frame.
It uses `backbone.layer4` and excludes zero-heat maps from the means.
The reported means were 0.3309 for correct predictions and 0.2167 for wrong predictions.
