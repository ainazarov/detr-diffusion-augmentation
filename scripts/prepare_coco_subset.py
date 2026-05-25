from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any


ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
IMAGE_ARCHIVE_URLS = {
    "train": "http://images.cocodataset.org/zips/train2017.zip",
    "val": "http://images.cocodataset.org/zips/val2017.zip",
}
DEFAULT_CACHE_DIR = Path("data/raw_coco")
DEFAULT_ANNOTATIONS_DIR = DEFAULT_CACHE_DIR / "annotations"
SPLITS = ("train", "val")

# DEFAULT_CLASSES = [
#     "person",
#     "bicycle",
#     "car",
#     "motorcycle",
#     "bus",
#     "truck",
#     "traffic light",
#     "stop sign",
#     "fire hydrant",
#     "parking meter",
# ]

DEFAULT_CLASSES = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']

def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"Using cached {destination}")
        return

    print(f"Downloading {url}")

    def report(blocks: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(blocks * block_size, total_size)
        percent = downloaded / total_size * 100
        sys.stdout.write(
            f"\r  {downloaded / 1024 / 1024:7.1f}MB / "
            f"{total_size / 1024 / 1024:7.1f}MB ({percent:5.1f}%)"
        )
        sys.stdout.flush()

    urllib.request.urlretrieve(url, destination, reporthook=report)
    print()


def load_instances(annotations_dir: Path, split: str) -> dict[str, Any]:
    annotation_path = annotations_dir / f"instances_{split}2017.json"
    with annotation_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def has_detection_annotations(annotations_dir: Path) -> bool:
    return all(
        (annotations_dir / f"instances_{split}2017.json").exists()
        for split in SPLITS
    )


def extract_zip(zip_path: Path, destination: Path, expected_dir: Path) -> None:
    if expected_dir.exists():
        print(f"Using extracted {expected_dir}")
        return
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")

    print(f"Extracting {zip_path} -> {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zip_file:
        zip_file.extractall(destination)


def resolve_zip(explicit_zip: Path | None, candidates: list[Path], label: str) -> Path:
    if explicit_zip is not None:
        if not explicit_zip.exists():
            raise FileNotFoundError(f"{label} zip not found: {explicit_zip}")
        return explicit_zip

    for candidate in candidates:
        if candidate.exists():
            print(f"Using local {label} zip: {candidate}")
            return candidate

    checked = "\n  ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Could not find {label} zip. Put it in one of these locations or pass "
        f"the matching --*-zip argument:\n  {checked}"
    )


def resolve_annotations_dir(
    annotations_dir: Path,
    cache_dir: Path,
    annotations_zip: Path | None,
    download_if_missing: bool,
) -> Path:
    candidates = [
        annotations_dir,
        cache_dir / "annotations",
        Path("data/raw_coco_annotations/annotations"),
    ]
    for candidate in candidates:
        if has_detection_annotations(candidate):
            print(f"Using local annotations: {candidate}")
            return candidate

    if download_if_missing:
        zip_path = annotations_zip or cache_dir / "annotations_trainval2017.zip"
        download_file(ANNOTATIONS_URL, zip_path)
    else:
        zip_path = resolve_zip(
            annotations_zip,
            [
                cache_dir / "annotations_trainval2017.zip",
                Path("data") / "annotations_trainval2017.zip",
                Path("annotations_trainval2017.zip"),
            ],
            "annotations",
        )
    extract_zip(zip_path, cache_dir, cache_dir / "annotations")
    extracted_annotations = cache_dir / "annotations"
    if not has_detection_annotations(extracted_annotations):
        raise FileNotFoundError(
            "Expected instances_train2017.json and instances_val2017.json "
            f"under {extracted_annotations}"
        )
    return extracted_annotations


def resolve_image_dir(
    split: str,
    local_dir: Path | None,
    image_cache_dir: Path,
    legacy_cache_dir: Path,
    image_zip: Path | None,
    download_if_missing: bool,
) -> Path:
    if local_dir is not None:
        if not local_dir.exists():
            raise FileNotFoundError(f"Local {split} image directory not found: {local_dir}")
        return local_dir

    candidates = [
        image_cache_dir / f"{split}2017",
        legacy_cache_dir / f"{split}2017",
        Path("data") / f"{split}2017",
    ]
    for candidate in candidates:
        if candidate.exists():
            print(f"Using local {split} images: {candidate}")
            return candidate

    expected_dir = image_cache_dir / f"{split}2017"
    if download_if_missing:
        zip_path = image_zip or image_cache_dir / f"{split}2017.zip"
        download_file(IMAGE_ARCHIVE_URLS[split], zip_path)
    else:
        zip_path = resolve_zip(
            image_zip,
            [
                image_cache_dir / f"{split}2017.zip",
                legacy_cache_dir / f"{split}2017.zip",
                Path("data") / f"{split}2017.zip",
                Path(f"{split}2017.zip"),
            ],
            f"{split} images",
        )

    extract_zip(zip_path, image_cache_dir, expected_dir)
    return expected_dir


def choose_images(
    instances: dict[str, Any],
    category_ids: set[int],
    max_images: int,
    min_per_class: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    images_by_id = {image["id"]: image for image in instances["images"]}
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for ann in instances["annotations"]:
        if ann["category_id"] in category_ids and ann.get("iscrowd", 0) == 0:
            annotations_by_image[ann["image_id"]].append(ann)

    selected_image_ids: list[int] = []
    selected_id_set: set[int] = set()
    category_counts = {category_id: 0 for category_id in category_ids}

    candidates = sorted(
        annotations_by_image.items(),
        key=lambda item: (
            -len({ann["category_id"] for ann in item[1]}),
            item[0],
        ),
    )

    while len(selected_image_ids) < max_images:
        needed = {
            category_id
            for category_id, count in category_counts.items()
            if count < min_per_class
        }
        if not needed:
            break

        best_image_id = None
        best_annotations: list[dict[str, Any]] = []
        best_gain = 0

        for image_id, anns in candidates:
            if image_id in selected_id_set:
                continue
            gain = len({ann["category_id"] for ann in anns} & needed)
            if gain > best_gain:
                best_image_id = image_id
                best_annotations = anns
                best_gain = gain

        if best_image_id is None:
            break

        selected_image_ids.append(best_image_id)
        selected_id_set.add(best_image_id)
        for ann in best_annotations:
            category_counts[ann["category_id"]] += 1

    for image_id, anns in candidates:
        if len(selected_image_ids) >= max_images:
            break
        if image_id in selected_id_set:
            continue
        selected_image_ids.append(image_id)
        selected_id_set.add(image_id)
        for ann in anns:
            category_counts[ann["category_id"]] += 1

    selected_images = [images_by_id[image_id] for image_id in selected_image_ids]
    selected_annotations = [
        ann
        for image_id in selected_id_set
        for ann in annotations_by_image[image_id]
    ]
    return selected_images, selected_annotations


def write_subset_annotations(
    instances: dict[str, Any],
    selected_categories: list[dict[str, Any]],
    selected_images: list[dict[str, Any]],
    selected_annotations: list[dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset = {
        "info": instances.get("info", {}),
        "licenses": instances.get("licenses", []),
        "categories": selected_categories,
        "images": selected_images,
        "annotations": selected_annotations,
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(subset, file)


def materialize_images(
    images: list[dict[str, Any]],
    output_dir: Path,
    source_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images, start=1):
        file_name = image["file_name"]
        destination = output_dir / file_name
        if destination.exists():
            continue

        source = source_dir / file_name
        if not source.exists():
            raise FileNotFoundError(f"Missing source image: {source}")

        if index % 100 == 0 or index == len(images):
            print(f"  copied {index}/{len(images)} images")
        shutil.copy2(source, destination)


def prepare_split(
    instances: dict[str, Any],
    split: str,
    output_root: Path,
    selected_categories: list[dict[str, Any]],
    max_images: int,
    min_per_class: int,
    source_dir: Path,
) -> None:
    category_ids = {category["id"] for category in selected_categories}
    selected_images, selected_annotations = choose_images(
        instances=instances,
        category_ids=category_ids,
        max_images=max_images,
        min_per_class=min_per_class,
    )

    split_dir = output_root / split
    annotation_path = output_root / "annotations" / f"instances_{split}.json"

    materialize_images(selected_images, split_dir, source_dir)
    write_subset_annotations(
        instances,
        selected_categories,
        selected_images,
        selected_annotations,
        annotation_path,
    )

    category_totals: dict[int, int] = defaultdict(int)
    for ann in selected_annotations:
        category_totals[ann["category_id"]] += 1

    print(
        f"Wrote {split}: {len(selected_images)} images, "
        f"{len(selected_annotations)} annotations -> {annotation_path}"
    )
    for category in selected_categories:
        print(f"  {category['name']}: {category_totals[category['id']]} boxes")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unpack local COCO 2017 archives and prepare a 10-class subset."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/coco_subset"),
        help="Destination folder used by the notebook.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Folder containing local COCO zips and extracted annotations/images.",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=DEFAULT_ANNOTATIONS_DIR,
        help=(
            "Directory containing instances_train2017.json and "
            "instances_val2017.json."
        ),
    )
    parser.add_argument(
        "--image-cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Where train2017/val2017 folders are extracted.",
    )
    parser.add_argument(
        "--annotations-zip",
        type=Path,
        default=None,
        help="Path to manually downloaded annotations_trainval2017.zip.",
    )
    parser.add_argument(
        "--train-zip",
        type=Path,
        default=None,
        help="Path to manually downloaded train2017.zip.",
    )
    parser.add_argument(
        "--val-zip",
        type=Path,
        default=None,
        help="Path to manually downloaded val2017.zip.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=DEFAULT_CLASSES,
        help="COCO category names to keep. Use at least 10 for the homework.",
    )
    parser.add_argument("--train-images", type=int, default=500)
    parser.add_argument("--val-images", type=int, default=100)
    parser.add_argument(
        "--min-per-class",
        type=int,
        default=20,
        help="Greedy target for the minimum number of boxes per class per split.",
    )
    parser.add_argument(
        "--download-if-missing",
        action="store_true",
        help=(
            "Download missing COCO archives. By default the script only uses "
            "local zips or extracted folders."
        ),
    )
    parser.add_argument(
        "--local-train-dir",
        type=Path,
        default=None,
        help="Optional existing train2017 image directory to copy from.",
    )
    parser.add_argument(
        "--local-val-dir",
        type=Path,
        default=None,
        help="Optional existing val2017 image directory to copy from.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.classes) < 10:
        raise ValueError("The homework requires at least 10 COCO classes.")

    annotations_dir = resolve_annotations_dir(
        args.annotations_dir,
        args.cache_dir,
        args.annotations_zip,
        args.download_if_missing,
    )

    image_dirs: dict[str, Path] = {}
    for split in SPLITS:
        local_dir = args.local_train_dir if split == "train" else args.local_val_dir
        image_zip = args.train_zip if split == "train" else args.val_zip
        image_dirs[split] = resolve_image_dir(
            split=split,
            local_dir=local_dir,
            image_cache_dir=args.image_cache_dir,
            legacy_cache_dir=args.cache_dir,
            image_zip=image_zip,
            download_if_missing=args.download_if_missing,
        )

    train_instances = load_instances(annotations_dir, "train")
    val_instances = load_instances(annotations_dir, "val")

    categories_by_name = {
        category["name"]: category for category in train_instances["categories"]
    }
    missing = [name for name in args.classes if name not in categories_by_name]
    if missing:
        raise ValueError(f"Unknown COCO categories: {missing}")

    selected_categories = [categories_by_name[name] for name in args.classes]
    args.output_root.mkdir(parents=True, exist_ok=True)

    prepare_split(
        train_instances,
        "train",
        args.output_root,
        selected_categories,
        args.train_images,
        args.min_per_class,
        image_dirs["train"],
    )
    prepare_split(
        val_instances,
        "val",
        args.output_root,
        selected_categories,
        args.val_images,
        args.min_per_class,
        image_dirs["val"],
    )

    print("\nDone. Notebook paths are ready:")
    print(f"  train images: {args.output_root / 'train'}")
    print(f"  val images:   {args.output_root / 'val'}")
    print(f"  annotations:  {args.output_root / 'annotations'}")


if __name__ == "__main__":
    main()
