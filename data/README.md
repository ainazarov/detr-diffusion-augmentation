# Data Preparation Guide

This project expects a COCO-format subset with at least 10 classes.

## Recommended Source

Use the official COCO 2017 dataset. Download these files manually and place
them in `data/raw_coco/`:

```text
annotations_trainval2017.zip
train2017.zip
val2017.zip
```

The helper script extracts them under `data/raw_coco/` and copies the selected
subset into the notebook's expected folder.

```bash
python scripts/prepare_coco_subset.py
```

By default, the script keeps these 10 classes:

```text
person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign, cat, dog
```

It writes the subset to `data/coco_subset/`, matching the notebook config. The
default subset size is 500 training images and 100 validation images. The full
COCO image archives are large, so expect roughly 20GB of archive files plus
extracted files. You can change the subset size, for example:

```bash
python scripts/prepare_coco_subset.py --train-images 1000 --val-images 200
```

If your manually downloaded files are somewhere else, pass them explicitly:

```bash
python scripts/prepare_coco_subset.py \
  --annotations-zip /path/to/annotations_trainval2017.zip \
  --train-zip /path/to/train2017.zip \
  --val-zip /path/to/val2017.zip
```

If you already have `train2017/` and `val2017/` locally, pass them to avoid
extracting the full image archives again:

```bash
python scripts/prepare_coco_subset.py \
  --local-train-dir /path/to/train2017 \
  --local-val-dir /path/to/val2017
```

## Expected Structure

```text
data/
|-- coco_subset/
|   |-- train/
|   |   `-- images...
|   |-- val/
|   |   `-- images...
|   `-- annotations/
|       |-- instances_train.json
|       `-- instances_val.json
`-- README.md
```

You can keep a different structure, but update paths in the notebook config accordingly.

## Subset Requirements

- At least 10 object categories.
- Consistent category mapping between train and validation annotations.
- Enough examples per class to make metrics meaningful.

## Notes

- Do not commit raw full COCO data if repository size is restricted.
- Document how the subset was created in `README.md` (class list, image count, split strategy).
