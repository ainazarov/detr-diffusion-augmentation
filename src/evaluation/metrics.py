from __future__ import annotations

from typing import Any

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm.auto import tqdm


def _cxcywh_to_xyxy_abs(boxes: torch.Tensor, size_hw: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.float32)
    boxes = boxes.float()
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    normalized = torch.stack([x1, y1, x2, y2], dim=-1)
    height, width = size_hw[0].float(), size_hw[1].float()
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return normalized * scale


@torch.no_grad()
def evaluate_map(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    image_processor: Any,
    device: torch.device,
    score_threshold: float = 0.05,
    allowed_label_ids: set[int] | None = None,
) -> dict[str, float]:
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox")

    for batch in tqdm(dataloader, desc="mAP eval", leave=False):
        pixel_values = batch["pixel_values"].to(device)
        pixel_mask = batch.get("pixel_mask")
        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(device)

        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)

        target_sizes = torch.stack([label["orig_size"] for label in batch["labels"]])
        processed = image_processor.post_process_object_detection(
            outputs,
            threshold=score_threshold,
            target_sizes=target_sizes,
        )
        if allowed_label_ids is not None:
            allowed = torch.tensor(
                sorted(allowed_label_ids),
                dtype=torch.int64,
                device=processed[0]["labels"].device if processed else "cpu",
            )
            for pred in processed:
                keep = torch.isin(pred["labels"], allowed)
                pred["boxes"] = pred["boxes"][keep]
                pred["scores"] = pred["scores"][keep]
                pred["labels"] = pred["labels"][keep]

        predictions = []
        targets = []
        for pred, target in zip(processed, batch["labels"], strict=True):
            predictions.append(
                {
                    "boxes": pred["boxes"].detach().cpu(),
                    "scores": pred["scores"].detach().cpu(),
                    "labels": pred["labels"].detach().cpu().to(torch.int64),
                }
            )
            targets.append(
                {
                    "boxes": _cxcywh_to_xyxy_abs(
                        target["boxes"].detach().cpu(),
                        target["orig_size"].detach().cpu(),
                    ),
                    "labels": target["class_labels"].detach().cpu().to(torch.int64),
                }
            )

        metric.update(predictions, targets)

    values = metric.compute()
    return {
        "map": float(values["map"].item()),
        "map_50": float(values["map_50"].item()),
    }
