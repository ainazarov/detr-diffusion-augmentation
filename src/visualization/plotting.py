from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image


def plot_losses(
    train_cls: list[float],
    train_bbox: list[float],
    val_cls: list[float],
    val_bbox: list[float],
    save_path: str | Path,
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_cls) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_cls, label="train")
    axes[0].plot(epochs, val_cls, label="val")
    axes[0].set_title("Classification loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()

    axes[1].plot(epochs, train_bbox, label="train")
    axes[1].plot(epochs, val_bbox, label="val")
    axes[1].set_title("BBox regression loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def draw_prediction_boxes(
    image: Image.Image,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    id2label: dict[int, str],
    score_threshold: float = 0.5,
):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image)
    ax.axis("off")

    for box, score, label in zip(boxes_xyxy, scores, labels):
        if score < score_threshold:
            continue
        x1, y1, x2, y2 = box.tolist()
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)
        caption = f"{id2label.get(int(label), str(label))}: {float(score):.2f}"
        ax.text(x1, y1, caption, color="white", fontsize=8, bbox={"facecolor": "green"})
    return fig
