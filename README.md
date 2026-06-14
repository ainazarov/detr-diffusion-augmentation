
# DETR + Diffusion Augmentation Ablation Study

This repository is a compact object-detection ablation study: fine-tune DETR on a COCO animal subset, then test whether synthetic rare-class images from Stable Diffusion + ControlNet improve validation performance.

<p align="center">
  <img src="outputs/figures/showcase.jpg" alt="DETR detection and diffusion augmentation showcase" width="96%">
</p>

## Project Summary

The project covers:

- COCO-format dataset preparation with 10 classes.
- DETR fine-tuning from a pretrained checkpoint.
- TensorBoard logging for classification and bounding-box losses.
- Checkpoint saving and profiler trace export.
- Validation metrics with `mAP` and `mAP50`.
- Per-class metrics and error analysis.
- Synthetic data generation for rare classes using Stable Diffusion + ControlNet.
- Baseline vs synthetic-data ablation to measure whether diffusion augmentation helps.

## Repository Layout

```text
.
|-- AGENTS.md
|-- README.md
|-- requirements.txt
|-- notebooks/
|   |-- detr_coco_subset_training.ipynb
|   |-- controlnet_rare_class_augmentation.ipynb
|   |-- detr_per_class_bear_analysis.ipynb
|   `-- tensorboard_visualization_wsl.ipynb
|-- src/
|   |-- data/
|   |-- training/
|   |-- evaluation/
|   `-- visualization/
|-- data/
|   |-- coco_subset/
|   |-- coco_subset_controlnet_bear_cat/
|   `-- README.md
|-- runs/
|-- checkpoints/
|-- profiler_traces/
`-- outputs/
    |-- figures/
    |-- metrics/
    `-- predictions/
```

## Environment

Recommended: Python 3.10+ with CUDA-capable PyTorch. The final runs were done with GPU support; Stable Diffusion generation expects CUDA and was configured for a 16 GB VRAM machine.

Install dependencies:

```bash
pip install -r requirements.txt
```

If needed, install the CUDA PyTorch wheel first, then the remaining requirements:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The ControlNet notebook uses `diffusers`, `accelerate`, `safetensors`, and `opencv-python`.

## Dataset

The project uses a COCO-format subset stored at:

```text
data/coco_subset/train/
data/coco_subset/val/
data/coco_subset/annotations/instances_train.json
data/coco_subset/annotations/instances_val.json
```

Selected classes:

```text
bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
```

Current split:

- Training images: 500
- Validation images: 100
- Validation boxes include 20 `bear` boxes and 20 `cat` boxes.

The rare classes selected for synthetic augmentation are:

```text
bear, cat
```

The ControlNet augmentation notebook writes an alternate training set:

```text
data/coco_subset_controlnet_bear_cat/train/
data/coco_subset_controlnet_bear_cat/annotations/instances_train.json
```

Current synthetic dataset summary:

- Source images used for generation: 50
- Synthetic images added: 70
- Original training images: 500
- Augmented training images: 570
- Added synthetic annotations: 46 bear boxes, 41 cat boxes

Validation is unchanged for both baseline and synthetic runs.

## Notebooks

### `notebooks/detr_coco_subset_training.ipynb`

Main training and evaluation notebook. It trains DETR, logs losses, saves checkpoints, evaluates `mAP`/`mAP50`, computes per-class metrics, saves prediction visualizations, and includes the final comparison table.

To run the ablation manually:

1. Run once with the baseline config active:

```python
train_images_dir: str = str(PROJECT_ROOT / 'data/coco_subset/train')
train_annotations: str = str(PROJECT_ROOT / 'data/coco_subset/annotations/instances_train.json')
```

1. Run again with the synthetic config active:

```python
train_images_dir: str = str(PROJECT_ROOT / 'data/coco_subset_controlnet_bear_cat/train')
train_annotations: str = str(PROJECT_ROOT / 'data/coco_subset_controlnet_bear_cat/annotations/instances_train.json')
```

1. Keep validation paths unchanged:

```python
val_images_dir: str = str(PROJECT_ROOT / 'data/coco_subset/val')
val_annotations: str = str(PROJECT_ROOT / 'data/coco_subset/annotations/instances_val.json')
```

The notebook auto-saves run-specific files:

```text
outputs/metrics/metrics_no_synth.json
outputs/metrics/metrics_synth.json
outputs/metrics/per_class_metrics_no_synth.json
outputs/metrics/per_class_metrics_synth.json
outputs/metrics/final_metrics_comparison.json
outputs/metrics/per_class_metrics_comparison.json
```

### `notebooks/controlnet_rare_class_augmentation.ipynb`

Generates synthetic `bear` and `cat` training examples with Stable Diffusion + ControlNet Canny. The control image is built from Canny edges plus bounding-box rectangles, so object layout is encouraged to remain aligned with original boxes. Re-running the notebook clears and regenerates the augmented dataset.

Important generation settings:

```text
base_model: runwayml/stable-diffusion-v1-5
controlnet_model: lllyasviel/sd-controlnet-canny
strength: 0.35
guidance_scale: 6.5
controlnet_conditioning_scale: 0.95
num_inference_steps: 28
```

Generated-image audit figures:

```text
outputs/predictions/controlnet_augmentation_audit_gallery.png
outputs/predictions/controlnet_selected_source_synthetic_grid.png
outputs/predictions/detr_notebook_controlnet_generated_audit.png
```

### `notebooks/detr_per_class_bear_analysis.ipynb`

Loads the saved DETR checkpoint and computes per-class metrics. It includes extra bear-focused visualizations, confidence histograms, and localization/error summaries.

### `notebooks/tensorboard_visualization_wsl.ipynb`

Standalone TensorBoard and scalar visualization notebook for WSL. It can read TensorBoard event files directly and plot the loss curves even if the TensorBoard iframe is stale.

## Model and Hyperparameters

Model:

```text
facebook/detr-resnet-50
```

Training settings:

```text
epochs: 8
batch_size: 4
optimizer: AdamW
learning_rate: 1e-5
weight_decay: 1e-4
score_threshold: 0.2
num_workers: 0
grad_clip_norm: 1.0
```

Losses logged to TensorBoard:

```text
train/loss_classification
train/loss_bbox
val/loss_classification
val/loss_bbox
```

## Results

Final validation metrics:


| Run                    | mAP     | mAP50   |
| ---------------------- | ------- | ------- |
| No synthetic data      | 0.5526  | 0.7516  |
| With synthetic data    | 0.5604  | 0.7739  |
| Delta synth - no synth | +0.0078 | +0.0224 |


Per-class highlights:


| Class | Val boxes | No-synth mAP | Synth mAP | Delta mAP | No-synth mAP50 | Synth mAP50 | Delta mAP50 |
| ----- | --------- | ------------ | --------- | --------- | -------------- | ----------- | ----------- |
| bear  | 20        | 0.7382       | 0.8182    | +0.0800   | 0.8305         | 0.9277      | +0.0971     |
| cat   | 20        | 0.6707       | 0.6976    | +0.0269   | 0.8901         | 0.9010      | +0.0109     |
| dog   | 32        | 0.5754       | 0.5896    | +0.0142   | 0.7677         | 0.8079      | +0.0402     |
| horse | 27        | 0.3911       | 0.4459    | +0.0549   | 0.5634         | 0.7101      | +0.1467     |


The target rare classes improved after adding synthetic examples, especially `bear`. Some non-target classes decreased slightly, which is expected in a small-data ablation because the synthetic data changes class balance and may introduce distribution shifts.

## Artifacts

TensorBoard logs:

```text
runs/events.out.tfevents.hw3
```

Profiler trace:

```text
profiler_traces/*.pt.trace.json
```

Checkpoints and reloadable model:

```text
checkpoints/epoch_000.pt ... checkpoints/epoch_007.pt
checkpoints/latest.pt
checkpoints/final_model/
```

Metrics:

```text
outputs/metrics/metrics.json
outputs/metrics/metrics_no_synth.json
outputs/metrics/metrics_synth.json
outputs/metrics/final_metrics_comparison.csv
outputs/metrics/per_class_metrics_comparison.csv
outputs/metrics/error_analysis_counts.json
```

Figures and visualizations:

```text
outputs/figures/loss_curves.png
outputs/figures/bear_score_histogram.png
outputs/predictions/example_prediction.png
outputs/predictions/prediction_gallery.png
outputs/predictions/error_analysis_examples.png
outputs/predictions/bear_validation_gallery.png
outputs/predictions/bear_localization_focus.png
outputs/predictions/controlnet_selected_source_synthetic_grid.png
outputs/predictions/detr_notebook_controlnet_generated_audit.png
```

## TensorBoard

From the project root:

```bash
tensorboard --logdir runs
```

Or use:

```text
notebooks/tensorboard_visualization_wsl.ipynb
```

That notebook scans event files, plots scalar losses directly, and launches a fresh TensorBoard server.

## Error Analysis

The main training notebook mines examples of:

- classification errors;
- localization errors;
- false positives;
- false negatives.

Saved outputs:

```text
outputs/predictions/error_analysis_examples.png
outputs/metrics/error_analysis_counts.json
```

The bear-focused notebook adds:

```text
outputs/metrics/bear_error_analysis.json
outputs/metrics/bear_error_analysis.csv
outputs/predictions/bear_validation_gallery.png
outputs/predictions/bear_localization_focus.png
```

## What was achieved

- Notebook with training and evaluation workflow.
- COCO subset with 10 classes.
- DETR fine-tuning from pretrained checkpoint.
- TensorBoard logs with classification and bbox losses.
- Checkpoints saved.
- Profiler trace saved.
- Loss plots saved.
- `mAP` and `mAP50` reported.
- Prediction visualizations saved.
- Error analysis included.
- Stable Diffusion + ControlNet augmentation notebook.
- Baseline vs synthetic ablation metrics.

