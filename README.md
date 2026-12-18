# Camera-trap species classification at known and unseen cameras

AI4Good 2026, Group B. We classify 60 species in iWildCam images.
We compare predictions for one image with predictions that combine images from the same camera visit.

| Report result | Training entry point | Where to read the result |
| --- | --- | --- |
| ResNet-50 baseline, individual changes, combinations and seeds | [ResNet-50](#resnet-50-and-the-26-comparison-runs) | `run/std_clean.json` |
| ResNet-50 CPU size, timing, confidence and INT8 scores | [CPU comparison](#resnet-50-on-an-x86-cpu) | `run/std_extras/` and `run/std_clean_int8.json` |
| DINOv2-L with DeepFaune weights, with and without mirrored views | [DINOv2-L](#dinov2-l-with-deepfaune-weights) | `results/burstpost/*/scores.csv` |
| Backbone, contrastive loss, averaging and duplicate comparisons | [Backbone comparisons](#backbone-and-burst-comparisons) | `results/runs.jsonl`, `results/burstpost/` and the duplicate notebook |
| EfficientNet-Lite0 student, ONNX size, timing and early exit | [EfficientNet-Lite0](#efficientnet-lite0-on-a-cpu) | Console output and `checkpoints/edge/` |
| ResNet-18, camera count, frozen BatchNorm and SWAD | [Earlier comparisons](#earlier-comparisons) | `results/runs.jsonl` and `results/summary/` |
| Camera probe, image masking and Grad-CAM | [Diagnostic instructions](diagnostics/README.md) | See the diagnostic instructions |

## Repository layout

- `iwildcam/`: Core training, scoring and data modules (`train.py`, `posthoc.py`, `burstpost.py`, `contrastive.py`, `swad.py`, `data.py`, `models.py`). Separate subpackages isolate each experiment track's training loop and BatchNorm or SWAD procedure: `iwildcam/dinov2/` (DINOv2 training and SWAD), `iwildcam/edge/` (teacher training, student distillation, ONNX export, CPU evaluation and burst inspection in `inspect_bursts.py`), and `iwildcam/pilots/` (ResNet-18 pilot methods and full-frame SWAD).
- `diagnostics/`: Background-shortcut diagnostics (camera probe, masking and Grad-CAM; see [diagnostics/README.md](diagnostics/README.md)).
- `configs/`: YAML experiment configurations under `std/`, `dinov2/`, `edge/`, `pilots/`, `modelC/`, `camcount/`, plus `reference.yaml` and `fast.yaml`.
- `run/`: ResNet-50 scoring, CPU/INT8 benchmarking and summary runners (`std_clean.py`, `std_extras.py`, `std_clean_int8.py`, `summary.py`, and log-probability inference helper `lp.py`).
- `scripts/`: Dataset helper scripts (`make_nobox_weights.py` and visual Fourier swap helper `fda_examples.py`).
- `notebooks/`: Exploratory data analysis (`01_data_explo.ipynb`) and burst duplicate audit (`02_bursts_and_duplicates.ipynb`).
- `data/`: Fixed split definitions, camera lists and taxonomy (see [data/README.md](data/README.md)).
- `prepare.py`, `prepare_crops.py`, `prepare_masks.py`: Image resizing, MegaDetector crop extraction and SAM mask preparation scripts.
- `assets/`: Static figure assets and generator (`make_figures.py`).
- `tests/`: Automated unit and protocol tests (`python -m pytest -q`).

## Set up the environment

Run the commands in Bash from the repository root. Use a separate checkout for each independent reproduction.
Use Linux x86-64 with a CUDA 12.4 compatible driver for training and GPU scoring.
The original shared environment used Python 3.12.3, PyTorch 2.6.0 and torchvision 0.21.0.
Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the locked packages.

```bash
set -e
uv sync --locked --python 3.12 --extra dev --extra crops --extra edge --extra detector --extra notebook
source .venv/bin/activate
python -m pytest -q
```

For ResNet-50 and DINOv2 training alone, use `uv sync --locked --python 3.12 --extra dev`.
The `edge` extra installs ONNX and ONNX Runtime. The `detector` extra adds PyTorch Wildlife and its import dependencies.
The `crops` extra adds OpenCV and Segment Anything. The `notebook` extra adds Jupyter.
The first model load requires network access or cached pretrained weights. Some model hosts require separate access.
The tests use local metadata and small fixtures. They do not reproduce trained scores or timing.

## Prepare the images

Accept the [iWildCam 2020 competition rules](https://www.kaggle.com/c/iwildcam-2020-fgvc7) and extract the archive.
Set `ARCHIVE` to the directory with `train/` and `iwildcam2020_megadetector_results.json`.
Keep the archive outside Git. The repository contains [metadata and split definitions](data/README.md).
It excludes the archive, prepared images, model weights, prediction caches and training logs.

```bash
export ARCHIVE=/path/to/iWildCam2020
unset IWILDCAM_DATA_ROOT
python prepare.py --source "$ARCHIVE" --height 224 --height 448 --skip-unlabelled
python prepare_crops.py --source "$ARCHIVE" --size 448 --conf 0.6
python prepare_crops.py --source "$ARCHIVE" --size 224 --conf 0.2 --out crops_s224_conf02
sha256sum data/crops_s448/index.csv
```

The original 448-pixel index had 195,479 rows.
Its SHA-256 was `82124ee639465795aa63b912a0566870615cd301cf5ad3337af89a68dafdb829`.
The archive contains some damaged files. Check the test counts below before comparing scores.
The preparation scripts reuse existing JPEGs. Use a separate output directory for each crop setting.
Full-frame ResNet-50 burst scoring also needs the 448-pixel crop index.

## Compare the same observations

`random_burst` measures transfer to other bursts at known cameras (ID).
`official_ood` holds out cameras (OOD). Both splits use the labelled images in the metadata.
The score is macro F1 over species present in the evaluated labels. Multiply by 100 for percentage points.
Subtract OOD from ID for the gap. Use the same score column, seed and filtering rule.

| Test split | Frames | Single-species frames | Sequences, `seq_id` | Bursts, `burst_id` | Single-species bursts |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_burst` | 25,537 | 24,636 | 3,868 | 1,926 | 1,911 |
| `official_ood` | 27,764 | 24,458 | 3,893 | 1,774 | 1,731 |

A burst can contain several sequences. ResNet-50 and DINOv2 use `burst_id`.
For crop training, each detected animal yields one crop. Each held-out image uses its highest-confidence crop.
Images without a detection retain the full frame.
Equal-weight burst scoring averages probabilities over detected frames. If none has a detection, it uses all frames.

| Measurement | ResNet-50 key | DINOv2 row and column |
| --- | --- | --- |
| Each frame alone | `full_frame_single` | `single frame`, `full_over_frames` |
| One burst prediction applied to each frame | `full_frame_burst` | `equal-weight burst averaging`, `full_over_frames` |
| One vote per burst against its most frequent label | `full_perburst` | `equal-weight burst averaging`, `full_over_bursts` |

Replace `full_` with `clean_` for ResNet-50 or `filtered_` for DINOv2 to exclude mixed-species bursts.
This analysis uses test labels to select bursts. It cannot identify clean bursts at deployment.
For tied labels, ResNet-50 uses the lowest class index. DINOv2 uses the first result of pandas `value_counts()`.

Training appends completed runs to `results/runs.jsonl`. Each trainer reuses only its own matching runs.
Older rows without a trainer remain in summaries. Training ignores them when it checks for completed runs.
Changing the checkpoint directory alone does not trigger training.
Keep each run with its original checkpoints and predictions. Start with empty output directories for new weights.
Use `python -m iwildcam.summarise` for the training summaries in `results/summary/`.
All supplied configurations disable external logging.

## ResNet-50 and the 26 comparison runs

The combined ResNet-50 configuration uses crops, RandAugment, class-balanced loss and SWAD parameter averaging.
Each run uses 448-pixel inputs, batch size 32 and at most 12 epochs.
The reference uses unweighted cross-entropy. The original October reference omitted `cb_beta`.
This version restores the unweighted default. The later default of 0.9999 produces a different comparison.
The class-balanced comparisons use 0.999.

```bash
for split in official_ood random_burst; do
    python -m iwildcam.train --config configs/reference.yaml --split "$split" --seed 2 --ckpt-dir ckpt_std
    for name in crops randaug_alone cb_alone crops_ra crops_cb crops_swad crops_ra_cb modelC_supcon everything; do
        python -m iwildcam.train --config "configs/std/$name.yaml" --split "$split" --seed 2
    done
    python -m iwildcam.train --config configs/std/modelC.yaml --split "$split" --seeds 1,2,3
done
python -m run.std_clean baseline:2 crops:2 randaug_alone:2 cb_alone:2 \
    crops_ra:2 crops_cb:2 crops_swad:2 crops_ra_cb:2 \
    modelC:1 modelC:2 modelC:3 modelC_supcon:2 everything:2
```

`ra` denotes RandAugment. `cb` denotes class-balanced loss. `modelC_supcon` adds supervised contrastive learning.
`everything` also fits a linear classifier before fine-tuning.
With matching checkpoints in `ckpt_std/`, run only the scoring command.
The scorer checks test image IDs and their order. It reuses predictions in `run/std_probs/`.
Read `run/std_clean.json`. Seed 2 uses the configuration name alone. Seeds 1 and 3 add `_seed1` and `_seed3`.
For a three-seed result, average the three matching values. Use the sample standard deviation across seeds.

Two separate configurations lack final scores in the original results.
`configs/std/modelC_clean.yaml` excludes undetected training images. `configs/std/supcon_alone.yaml` uses contrastive learning on full frames.

## ResNet-50 on an x86 CPU

Use the seed 2 checkpoints from the combined ResNet-50 configuration.
INT8 calibration uses 500 training rows. Select an available CPU core for the timing command.
The original timing used core 120, one thread and batch size 1.

```bash
(
    export CUDA_VISIBLE_DEVICES=''
    for mode in fp32 int8; do
        for split in official_ood random_burst; do
            python -m run.std_extras infer "$split" "$mode"
        done
    done
    CORE=120
    taskset -c "$CORE" python -m run.std_extras bench
    python -m run.std_extras score
    python -m run.std_clean_int8
)
```

Read `run/std_extras/bench.json` for serialized parameter size in decimal MB and median latency over 40 calls.
`run/std_extras/scores.json` compares all predictions with those above the 20th confidence percentile.
The percentile uses the evaluated set. It does not define a calibrated deployment threshold.
`run/std_clean_int8.json` contains the full and single-species scores.

## DINOv2-L with DeepFaune weights

DINOv2-L starts with the DeepFaune initiative's [v1.3 weights](https://huggingface.co/Addax-Data-Science/Deepfaune_v1.3) under CC BY-SA 4.0.
The team removed the `base_model.` prefix and the 34-class classifier.
Use the team's converted backbone if available. Otherwise, prepare the backbone from the public release.

```bash
mkdir -p models/deepfaune
curl --fail --location --max-time 900 \
    https://huggingface.co/Addax-Data-Science/Deepfaune_v1.3/resolve/477c96bc26081bc69fcfc42d4006861cc237154f/deepfaune-vit_large_patch14_dinov2.lvd142m.v3.pt \
    --output models/deepfaune/source.pt
python - <<'PY'
import torch
from safetensors.torch import save_file

state = torch.load("models/deepfaune/source.pt", map_location="cpu", weights_only=True)["state_dict"]
backbone = {key.removeprefix("base_model."): value.contiguous() for key, value in state.items()
            if key.startswith("base_model.") and not key.startswith("base_model.head.")}
assert "cls_token" in backbone and "blocks.23.norm1.weight" in backbone
save_file(backbone, "models/deepfaune/deepfaune_v1.3_vitl14_dinov2_backbone.safetensors")
PY
```

The final configuration uses 224-pixel inputs, 448-pixel crops, a linear probe, RandAugment and class-balanced loss.
It also uses camera-based contrastive batches and SWAD. Train and score seed 2 on each split.

```bash
cfg=configs/dinov2/lpft_crops_ra_cb_supcon_cam_swad_deepfaune_vitl14.yaml
for split in official_ood random_burst; do
    python -m iwildcam.dinov2.train --config "$cfg" --split "$split" --seed 2 --ckpt-dir checkpoints/dino
    python -m iwildcam.burstpost --config "$cfg" --split "$split" --seed 2 --ckpt-dir checkpoints/dino --no-flip
    python -m iwildcam.burstpost --config "$cfg" --split "$split" --seed 2 --ckpt-dir checkpoints/dino
done
```

The default averages the original and mirrored views. `--no-flip` uses only the original probabilities from the same cache.
It adds `-no-flip` to the output directory. Both commands write `scores.csv` and `chosen_on_val.json` under `results/burstpost/`.
Read the matching weighting row. The scorer selects confidence and class-frequency exponents on validation data.
Repeated-box weighting counts overlapping boxes at an intersection-over-union threshold of 0.9.

The relative weights path changes the run hash. For existing files, copy the matching checkpoint under its new name.
Keep the filename prefix unchanged. Apply the same substitution before `-a1.0.npz` in `results/posthoc/`.
Use only cached predictions for the identical configuration, image order and data.

| Split | Original suffix | Local suffix |
| --- | --- | --- |
| `official_ood` | `28025ac7` | `622d207d` |
| `random_burst` | `bb5ab482` | `a36f9b56` |

## Backbone and burst comparisons

Use the same DINOv2 trainer for all files under `configs/dinov2/`.
The prefix `screen_` selects backbone screening. `ft_` selects fine-tuning. `lpft_` fits a linear probe first.
The following example compares plain, family-based and camera-based training on ViT-B.

```bash
for name in ft_crops ft_crops_supcon_family ft_crops_supcon_cam ft_crops_swad ft_crops_supcon_cam_swad; do
    cfg="configs/dinov2/${name}_dinov2_vitb14.yaml"
    python -m iwildcam.dinov2.train --config "$cfg" --ckpt-dir checkpoints/dino
    python -m iwildcam.burstpost --config "$cfg" --ckpt-dir checkpoints/dino
done
```

For the three-seed linear-probe comparisons, use `lpft_crops`, `lpft_crops_supcon_family` and `lpft_crops_supcon_cam` as the prefixes.
For each seed, pass the same `--seed` to both commands.
For full-frame models, use `python -m iwildcam.posthoc --config "$cfg" --ckpt-dir checkpoints/dino` after training.
Use `--alpha` to interpolate weights. The default burst output directory includes non-default weights, such as `-a0.5`.
Supply several crop configurations after `--config` in `iwildcam.burstpost` for an ensemble.
The background replacement variant with masks first needs `python prepare_masks.py --checkpoint models/sam/sam_vit_h_4b8939.pth`.
Supply the SAM ViT-H weights separately. The target-camera variant uses unlabelled empty frames from held-out cameras.

Run [the duplicate analysis](notebooks/02_bursts_and_duplicates.ipynb) from the notebook directory with `ARCHIVE` set.
Place `iwildcam-2020-fgvc7.zip` and `iwildcam2020_train_annotations.json` in the directory named by `ARCHIVE`.
Section 5 uses the seed 0 OOD cache for `configs/dinov2/lpft_crops_deepfaune_vitl14.yaml`.
Generate it with the DINOv2 training and scoring commands above. Omit the seed override.
The duplicate analysis counts identical photographs separately from the main burst scores.

## EfficientNet-Lite0 on a CPU

The report describes a DINOv2-L teacher for the EfficientNet-Lite0 student.
The commands below use the ResNet-50 teacher from the available training configuration.
Keep separate teacher and student weights for each split. Use the team's original checkpoints for historical scoring.
The available teacher configuration uses full frames, RandAugment and a class-balance parameter of 0.99.
The student files do not establish which teacher checkpoint or command produced them.
Use these commands to test the training procedure. They cannot establish the reported score.

```bash
for split in official_ood random_burst; do
    prefix="checkpoints/edge/$split"
    python -m iwildcam.edge.train --config configs/edge/ref_randaug_cb099.yaml \
        --split "$split" --seed 2 --ckpt-dir "$prefix/teacher"
    teacher=("$prefix"/teacher/*.pt)
    test "${#teacher[@]}" -eq 1
    test -f "${teacher[0]}"
    python -m iwildcam.edge.distill_student --teacher-ckpt "${teacher[0]}" \
        --split "$split" --seed 2 --out "$prefix/student.pt"
done
```

Distillation uses 224-pixel crops at confidence 0.2. It selects the best validation epoch.
The original code disables teacher gradients and leaves the teacher in training mode.
BatchNorm can therefore use batch statistics and update its buffers.

### Export and score the student

With existing matching student weights, place them at `checkpoints/edge/<split>/student.pt` and start here.
The export script writes FP32 and dynamic INT8 ONNX files.
It prints file size in MiB, labelled MB, and mean classifier time over 200 calls after 20 warm-up calls.
It uses one ONNX Runtime thread, batch size 1 and synthetic input. It excludes detection and image loading.

```bash
for split in official_ood random_burst; do
    prefix="checkpoints/edge/$split"
    python -m iwildcam.edge.export_int8 --ckpt "$prefix/student.pt" --out-prefix "$prefix/student"
    for mode in fp32 int8; do
        python -m iwildcam.edge.eval_burst_early_exit --split "$split" --onnx "$prefix/student_$mode.onnx"
    done
done
python -m iwildcam.edge.realtime_edge_pipeline \
    --onnx checkpoints/edge/official_ood/student_fp32.onnx --n-bursts 20 --max-frames 2
```

The last command uses the script defaults for sequence count and frame limit.
For a confidence stop, set `--exit-conf` and `--max-frames` explicitly.
The detector downloads MegaDetector V6 `MDV6-yolov10-c` on first use.
The console reports detector, classifier and total time separately. The one-thread setting applies to the classifier.

### Interpret the historical CPU protocol

Both student checkpoints record a mean and standard deviation of 0.5 in each channel.
Both historical ONNX scripts instead apply ImageNet means `(0.485, 0.456, 0.406)` and deviations `(0.229, 0.224, 0.225)`.
This handoff preserves those settings. The validation and test scores during distillation use the student's own normalization.
Keep those scores separate from the ONNX scores.

Both ONNX scripts group rows by `seq_id` on the supplied metadata, despite the original term "burst".
The offline script scores every row first. It then averages the first 1, 2, 3, 5 or all rows in metadata order.
Rows without detections use the full frame. The simulated confidence stops use 0.75, 0.85, 0.90 and 0.95.
The script gives every row its sequence prediction and computes macro F1 over frames.

The online script reads 448-pixel full frames and accepts the first animal box with confidence at least 0.25.
It skips frames without a detection. Its frame limit counts classified detections.
A sequence with no accepted detection returns `empty`.
The two scripts measure different operations. The offline score does not establish online accuracy.

## Earlier comparisons

For the original frozen BatchNorm and dense averaging comparisons, compare validation macro F1 at seed 2.
Compare against the full-frame reference validation score from the ResNet-50 section.
The `_fast` configurations use ResNet-18 and the settings of `configs/fast.yaml`.

```bash
for name in freeze_batchnorm swad freeze_batchnorm_fast swad_fast; do
    python -m iwildcam.pilots.swad --config "configs/pilots/$name.yaml" --seed 2
done
python prepare_crops.py --source "$ARCHIVE" --size 224 --conf 0.6 --variant gray
python prepare_crops.py --source "$ARCHIVE" --size 224 --conf 0.6 --variant clahe
for name in lowconf gray clahe bg_swap; do
    for split in official_ood random_burst; do
        python -m iwildcam.edge.train --config "configs/edge/$name.yaml" --split "$split" --seed 2
    done
done
```

The low-confidence run uses the 0.2 index. The grayscale and local contrast commands use the source scripts' default threshold.
The background replacement run uses empty frames from held-out cameras.

### Training weights, visit sampling and camera folds

The pilot trainer uses the exported `ARCHIVE` for detection data.
The weight generator checks detections of any category. The animal-focus loss uses animal boxes.
A weight of zero removes that image from training.

```bash
python -m scripts.make_nobox_weights --weight 0 --out data/weights/nobox_w0.csv
python -m scripts.make_nobox_weights --weight 0.2 --out data/weights/nobox_w0.2.csv
python -m scripts.make_nobox_weights --weight 0 --conf 0.3 --out data/weights/nobox_c03_w0.csv
python -m scripts.make_nobox_weights --weight 0 --conf 0.8 --out data/weights/nobox_c08_w0.csv
for split in official_ood random_burst; do
    for cfg in configs/fast.yaml configs/pilots/exp_a_nobox_w0.yaml configs/pilots/exp_f_focus.yaml; do
        python -m iwildcam.pilots.train --config "$cfg" --split "$split" --seeds 0,1,2,3,4
    done
    for name in exp_a_nobox_w02 exp_c_fda; do
        python -m iwildcam.pilots.train --config "configs/pilots/$name.yaml" --split "$split" --seeds 0,1,2
    done
    epochs=18
    if [ "$split" = random_burst ]; then epochs=19; fi
    python -m iwildcam.pilots.train --config configs/pilots/exp_b_visit10.yaml \
        --split "$split" --epochs "$epochs" --seeds 0,1,2
done
python -m iwildcam.pilots.train --config configs/pilots/exp_b_control.yaml --split official_ood --seed 0
for cfg in configs/pilots/cv5*.yaml; do
    for fold in 0 1 2 3 4; do
        python -m iwildcam.pilots.train --config "$cfg" --cv-fold "$fold" --seed 0
    done
done
```

The five folds partition the OOD training cameras. Read validation predictions in `results/cv5/`.
These runs have no test score. The training summary records frame scores.
The original pilot trainer sends additional burst metrics only when the optional W&B logger is active.

### ResNet-18 crop controls and camera count

```bash
for split in official_ood random_burst; do
    for cfg in configs/modelC/*.yaml; do
        python -m iwildcam.train --config "$cfg" --split "$split" --seeds 0,1,2
    done
done
python -m run.summary
for cfg in configs/camcount/*.yaml; do
    python -m iwildcam.train --config "$cfg"
done
python -m iwildcam.summarise
```

`run.summary` compares the 0.999 controls with SWAD. It can also read historical controls from `results/shared_runs.jsonl`.
The camera-count files specify nested samples of 12, 24 or 48 cameras and 200, 400 or 800 rows per camera.
The camera-count commands use the seeds in those files. They do not establish the full historical run schedule.

## Sources and limitations

The course starter supplies the fixed splits, metadata and reference model.
The Wildlife Conservation Society and its partners collected the photographs.
The species labels and sequence identifiers use the 2022 annotations.
See [Beery, Cole and Gjoka, iWildCam 2020](https://arxiv.org/abs/2004.10340) and [Koh et al., WILDS](https://arxiv.org/abs/2012.07421).
The crop and prediction methods build on the [iWildCam 2021 winning implementation](https://github.com/alcunha/iwildcam2021ufam).
The averaging code follows [SWAD](https://github.com/khanrc/swad).

| Source revision | Contribution |
| --- | --- |
| `6f508d8` | Group starter and experiment records |
| `7a4e8fc` | ResNet-50 training, scoring, CPU quantization and camera counts |
| `49b9ce6` | Additional ResNet-50 configurations, complete test image checks and the unweighted baseline |
| `01e5152` | DINOv2, backbone screening, contrastive learning and burst analysis |
| `696a2ff` | Crop variants, teacher training, distillation and CPU scripts |
| `911dfcf` and `fa5b426` | Full-frame SWAD and frozen BatchNorm |
| `dbbcc9d` | ResNet-18 pilot methods and camera folds |

The final DINOv2-L configuration came from the team's run directory.
The training loops share model construction, data loading and optimization helpers.
The DINOv2 and ResNet trainers retain their respective averaging and BatchNorm procedures.
Changes in hardware, pretrained weights and external packages can affect scores and timing.
A successful test run does not verify GPU training, the reported scores or CPU performance.

## AI use

OpenAI Codex assisted with code integration, cleanup, dependency repairs, tests and these instructions.
Google Gemini (Gemini 4 Neon) assisted with reviewing inconsistencies and errors in the code and documentation, and with final repository cleanup.
