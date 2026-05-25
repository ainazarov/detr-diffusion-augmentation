from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = dict(batch)
    moved["pixel_values"] = moved["pixel_values"].to(device)
    if moved.get("pixel_mask") is not None:
        moved["pixel_mask"] = moved["pixel_mask"].to(device)

    labels = []
    for label in moved["labels"]:
        labels.append({key: value.to(device) for key, value in label.items()})
    moved["labels"] = labels
    return moved


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter | None = None,
    grad_clip_norm: float | None = None,
    profiler: Any = None,
) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    cls_sum = 0.0
    bbox_sum = 0.0

    progress = tqdm(dataloader, desc=f"train epoch {epoch}", leave=False)
    for step, batch in enumerate(progress):
        batch = move_batch_to_device(batch, device)
        outputs = model(
            pixel_values=batch["pixel_values"],
            pixel_mask=batch.get("pixel_mask"),
            labels=batch["labels"],
        )
        loss = outputs.loss
        loss_dict = outputs.loss_dict

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        if profiler is not None:
            profiler.step()

        step_loss = float(loss.detach().cpu().item())
        step_cls = float(loss_dict.get("loss_ce", torch.tensor(0.0)).detach().cpu().item())
        step_bbox = float(
            loss_dict.get("loss_bbox", torch.tensor(0.0)).detach().cpu().item()
        )

        loss_sum += step_loss
        cls_sum += step_cls
        bbox_sum += step_bbox
        progress.set_postfix(loss=f"{step_loss:.4f}")

        if writer is not None:
            global_step = epoch * len(dataloader) + step
            writer.add_scalar("train/loss_total", step_loss, global_step)
            writer.add_scalar("train/loss_classification", step_cls, global_step)
            writer.add_scalar("train/loss_bbox", step_bbox, global_step)

    n = max(len(dataloader), 1)
    return {
        "loss_total": loss_sum / n,
        "loss_classification": cls_sum / n,
        "loss_bbox": bbox_sum / n,
    }


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    cls_sum = 0.0
    bbox_sum = 0.0

    for batch in tqdm(dataloader, desc="val", leave=False):
        batch = move_batch_to_device(batch, device)
        outputs = model(
            pixel_values=batch["pixel_values"],
            pixel_mask=batch.get("pixel_mask"),
            labels=batch["labels"],
        )
        loss_sum += float(outputs.loss.detach().cpu().item())
        cls_sum += float(
            outputs.loss_dict.get("loss_ce", torch.tensor(0.0)).detach().cpu().item()
        )
        bbox_sum += float(
            outputs.loss_dict.get("loss_bbox", torch.tensor(0.0)).detach().cpu().item()
        )

    n = max(len(dataloader), 1)
    return {
        "loss_total": loss_sum / n,
        "loss_classification": cls_sum / n,
        "loss_bbox": bbox_sum / n,
    }


def save_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    extra: dict[str, Any] | None = None,
) -> None:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if extra:
        state.update(extra)
    torch.save(state, checkpoint_path)
