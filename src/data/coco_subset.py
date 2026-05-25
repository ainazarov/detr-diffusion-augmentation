from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset


@dataclass(frozen=True)
class CocoPaths:
    images_dir: Path
    annotations_path: Path


def build_label_mappings(coco: COCO) -> tuple[dict[int, str], dict[str, int]]:
    categories = coco.loadCats(coco.getCatIds())
    categories = sorted(categories, key=lambda x: x["id"])
    id2label = {cat["id"]: cat["name"] for cat in categories}
    label2id = {name: idx for idx, name in id2label.items()}
    return id2label, label2id


class CocoDetectionSubset(Dataset):
    """
    COCO dataset wrapper returning raw image + DETR-style target dictionary.

    The output target format is suitable for Hugging Face DETR processors,
    which expect COCO category ids in `class_labels` and boxes in XYWH.
    """

    def __init__(
        self,
        images_dir: str | Path,
        annotations_path: str | Path,
        include_empty_images: bool = False,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.annotations_path = Path(annotations_path)
        self.coco = COCO(str(self.annotations_path))
        self.image_ids = sorted(self.coco.imgs.keys())
        if not include_empty_images:
            self.image_ids = [
                image_id
                for image_id in self.image_ids
                if len(self.coco.getAnnIds(imgIds=[image_id])) > 0
            ]

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[Image.Image, dict[str, Any]]:
        image_id = self.image_ids[index]
        image_info = self.coco.loadImgs([image_id])[0]
        image_path = self.images_dir / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")

        ann_ids = self.coco.getAnnIds(imgIds=[image_id])
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        class_labels = []
        area = []
        iscrowd = []

        for ann in anns:
            boxes.append(ann["bbox"])  # COCO XYWH
            class_labels.append(ann["category_id"])
            area.append(ann.get("area", ann["bbox"][2] * ann["bbox"][3]))
            iscrowd.append(ann.get("iscrowd", 0))

        boxes_tensor = (
            torch.tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_tensor = (
            torch.tensor(class_labels, dtype=torch.int64)
            if class_labels
            else torch.zeros((0,), dtype=torch.int64)
        )
        area_tensor = (
            torch.tensor(area, dtype=torch.float32)
            if area
            else torch.zeros((0,), dtype=torch.float32)
        )
        iscrowd_tensor = (
            torch.tensor(iscrowd, dtype=torch.int64)
            if iscrowd
            else torch.zeros((0,), dtype=torch.int64)
        )

        target = {
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "boxes": boxes_tensor,
            "class_labels": labels_tensor,
            "area": area_tensor,
            "iscrowd": iscrowd_tensor,
            "orig_size": torch.tensor([image_info["height"], image_info["width"]]),
            "size": torch.tensor([image_info["height"], image_info["width"]]),
        }
        return image, target

