# MultiPhys-EF

MultiPhys-EF estimates left ventricular ejection fraction (LVEF) from apical four-chamber (A4C) and two-chamber (A2C) echocardiography videos. It combines video-transformer appearance features, segmentation-derived ventricular geometry and a motion model. View-specific regression heads support both biplane and single-view examinations.

## Prediction pipeline

A single inference or evaluation command runs all three branches and combines their outputs:

1. **Appearance:** the video transformer extracts features from each available view, and the corresponding regression head estimates LVEF.
2. **Geometry:** two segmenters identify the ventricular cavity; end-diastolic and end-systolic masks are used to compute Simpson-based LVEF estimates.
3. **Motion:** a R(2+1)D-18 network estimates LVEF from video clips, using A4C when available and A2C otherwise.

The fitted bundle combines these estimates and applies the view-specific prediction and patient-anchor steps. Geometry and motion do not require separate inference commands. Their model weights are loaded together with the appearance checkpoint.

## Validation performance

On the EchoRisk public validation set (156 examinations), the final model obtained the following results using cached features:

| Metric | Result |
| --- | ---: |
| Mean absolute error (LVEF percentage points) | 3.9595 |
| Root mean squared error (LVEF percentage points) | 5.1041 |
| Pearson correlation | 0.7000 |

Exact cold-start inference from DICOM files yielded an MAE of 3.9597 on the same set. These are validation results.

## Installation

Use Python 3.11 and a CUDA-capable GPU. Install a PyTorch and torchvision build compatible with your CUDA environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Model files

Place the trained model files in `model/`, or set `ECHO_WEIGHTS_ROOT` to a directory with the same structure:

```text
model/
├── full_training/
│   ├── backbone.pt
│   └── infer_bundle.npz
├── lv_seg_a.pt
├── lv_seg_b.pt
└── echonet_r2plus1d_18.pt
```

`backbone.pt` contains the appearance encoder. `infer_bundle.npz` contains the fitted regression heads and fusion parameters. The remaining files are the two segmentation models and the motion model. These model files are supplied separately.

```bash
export ECHO_WEIGHTS_ROOT=/path/to/model
```

## Data format

Inference and evaluation use a CSV with one row per examination:

```text
patient_id,timepoint,video_a4c,video_a2c,lvef
patient_001,T1,patient_001/T1/a4c.dcm,patient_001/T1/a2c.dcm,62
```

Video paths are relative to `--dicom-root`. Leave a view field empty if it is unavailable. `lvef` is required for training and evaluation, and optional for inference. Prepare patient-level splits before training to keep examinations from the same patient together.

## Inference

```bash
python infer.py --split test \
  --labels /path/to/manifest.csv \
  --dicom-root /path/to/videos \
  --out output/predictions.csv
```

The output CSV contains `patient_id`, `timepoint` and `lvef_pred`. The default `exact` mode processes examinations individually. Use `--mode batched` to group examinations for faster inference; `--workers` and `--batch` control preprocessing workers and batch size.

## Evaluation

To run the complete inference pipeline with the configured model files and score a labelled dataset:

```bash
python evaluate.py \
  --labels /path/to/labels.csv \
  --dicom-root /path/to/videos \
  --out output/predictions.csv
```

The command writes predictions and reports MAE, RMSE and Pearson correlation. The same model directory is used for evaluation and inference. To score an existing prediction CSV without rerunning inference:

```bash
python score.py output/predictions.csv /path/to/labels.csv
```

## Branches and training

Inference and evaluation run all three branches:

| Branch | Model | Task training | Inference implementation |
| --- | --- | --- | --- |
| Appearance | MViT video encoder and fitted regression heads | The encoder is trained with `train.py`; regression parameters are loaded from the inference bundle. | `models.py`, `turbo_core.py`, `heads_bundle.py` |
| Geometry | Two LV-cavity segmentation models and Simpson volume estimation | Segmentation weights remain fixed during appearance training. | `models.py`, `extract.py`, `turbo_core.py` |
| Motion | R(2+1)D-18 LVEF regressor | Motion weights remain fixed during appearance training. | `turbo_core.py` |

The geometry branch segments the ventricular cavity, identifies end-diastolic and end-systolic frames from cavity area, and calculates LVEF from estimated volumes. The motion branch predicts LVEF from video clips. Their outputs are combined with appearance predictions using the fitted inference bundle.

Use the segmentation and motion checkpoints listed under Model files. Source-domain training scripts for these checkpoints are not included.

## Appearance model training

The training script trains the appearance network on the supplied patient-level training split. The segmentation and motion networks are loaded from checkpoints and are not retrained by this script. It uses biplane examinations, a Smooth L1 loss for LVEF, mixed precision and AdamW. By default, it trains the prediction head for 4 warm-up epochs, then fine-tunes the deeper encoder blocks for 12 epochs with a batch size of 6.

Training requires the pretrained EchoPrime encoder and the source-adapted checkpoint, in addition to the training CSV and DICOM files. First convert videos to cached NumPy arrays:

```bash
python prepare_cache.py \
  --labels /path/to/train.csv \
  --dicom-root /path/to/videos \
  --cache-dir /path/to/cache
```

Then train the appearance model:

```bash
python train.py \
  --train-csv /path/to/train.csv \
  --cache-dir /path/to/cache \
  --base-encoder /path/to/echo_prime_encoder.pt \
  --source-checkpoint /path/to/backbone_s1.pt \
  --out output/backbone.pt \
  --warmup 4 --epochs 12 --batch-size 6 --seed 0
```

The training CSV requires `patient_id`, `video_a4c`, `video_a2c` and `lvef`. Paths must match those used when preparing the cache. The script saves the final appearance-model checkpoint; the complete inference system also requires a fitted inference bundle corresponding to that checkpoint. 

## Repository structure

| File | Purpose |
| --- | --- |
| `prepare_cache.py` | Preprocess DICOM videos into training arrays. |
| `train.py` | Train and save the appearance network. |
| `infer.py` | Run the complete prediction pipeline. |
| `evaluate.py` | Run inference and score labelled examinations. |
| `score.py` | Calculate metrics from an existing prediction CSV. |
| `config.py` | Configure model-file locations. |
| `echolvef/models.py` | Video and segmentation model architectures. |
| `echolvef/data_dicom.py`, `data.py` | DICOM preprocessing and clip sampling. |
| `echolvef/extract.py`, `turbo_core.py` | Appearance, geometry and motion inference. |
| `echolvef/heads_bundle.py`, `fusion.py` | Fitted regression heads and signal fusion. |
