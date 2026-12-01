"""Visualization utilities for dataset samples and training curves."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def denormalize(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW tensor into a displayable HWC numpy array in [0, 1]."""
    img = image.detach().cpu().numpy().transpose((1, 2, 0))
    img = img * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img, 0.0, 1.0)


def _resolve_class_name(dataloader, label_idx: int) -> str:
    dataset = getattr(dataloader, "dataset", None)
    classes = getattr(dataset, "classes", None)
    if classes is not None and 0 <= label_idx < len(classes):
        return str(classes[label_idx])
    return str(label_idx)


def _finalize_figure(
    fig: plt.Figure,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def visualize_samples(
    dataloader,
    num_classes: int = 10,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot up to `num_classes` unique-class sample images from `dataloader`."""
    if num_classes < 1:
        raise ValueError("num_classes must be at least 1.")

    collected: list[tuple[torch.Tensor, str]] = []
    seen_labels: set[int] = set()

    for inputs, targets in dataloader:
        for img, target in zip(inputs, targets):
            label_idx = int(target.item())
            if label_idx not in seen_labels:
                seen_labels.add(label_idx)
                collected.append((img, _resolve_class_name(dataloader, label_idx)))
                if len(collected) >= num_classes:
                    break
        if len(collected) >= num_classes:
            break

    ncols = max(1, math.ceil(num_classes / 2))
    nrows = 1 if num_classes == 1 else 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 6))
    axes_list = list(np.atleast_1d(axes).flat)

    for idx, ax in enumerate(axes_list):
        if idx < len(collected):
            img, class_name = collected[idx]
            ax.imshow(denormalize(img))
            ax.set_title(class_name)
        ax.axis("off")

    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_training_curves(
    history: dict[str, list[float]],
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot training and validation loss and accuracy curves across epochs."""
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    train_acc = history.get("train_acc", [])
    val_acc = history.get("val_acc", [])

    num_epochs = max(len(train_loss), len(val_loss), len(train_acc), len(val_acc), 1)
    epochs = list(range(1, num_epochs + 1))

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    if train_loss:
        ax_loss.plot(epochs[: len(train_loss)], train_loss, label="Train Loss")
    if val_loss:
        ax_loss.plot(epochs[: len(val_loss)], val_loss, label="Val Loss")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    if train_loss or val_loss:
        ax_loss.legend()

    if train_acc:
        ax_acc.plot(epochs[: len(train_acc)], train_acc, label="Train Acc")
    if val_acc:
        ax_acc.plot(epochs[: len(val_acc)], val_acc, label="Val Acc")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, alpha=0.3)
    if train_acc or val_acc:
        ax_acc.legend()

    return _finalize_figure(fig, save_path=save_path, show=show)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Tiny ImageNet sample images.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="dataset/tiny-imagenet-200",
        help="Path to tiny-imagenet-200 directory (default: dataset/tiny-imagenet-200).",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=10,
        help="Number of unique classes to display (default: 10).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for loading samples (default: 32).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Number of DataLoader worker processes (default: 2).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Optional file path to save the sample grid figure.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively.",
    )
    return parser.parse_args()


def main() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from data.dataloader_lab2 import get_dataloaders

    args = parse_args()
    train_loader, _ = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    fig = visualize_samples(
        train_loader,
        num_classes=args.num_classes,
        save_path=args.save_path,
        show=args.show,
    )
    if not args.show:
        plt.close(fig)


if __name__ == "__main__":
    main()
