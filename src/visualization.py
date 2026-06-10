from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def save_figure(fig, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(confusion_matrix: np.ndarray, class_names, save_path: Path = None):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    if save_path is not None:
        save_figure(fig, save_path)
    else:
        plt.show()


def plot_training_history(history, save_dir: Path = None):
    history_dict = history.history
    if not history_dict:
        return

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history_dict.get("accuracy", []), label="train_accuracy")
    ax.plot(history_dict.get("val_accuracy", []), label="val_accuracy")
    ax.set_title("Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    if save_dir is not None:
        save_figure(fig, save_dir / "training_accuracy.png")
    else:
        plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history_dict.get("loss", []), label="train_loss")
    ax.plot(history_dict.get("val_loss", []), label="val_loss")
    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    if save_dir is not None:
        save_figure(fig, save_dir / "training_loss.png")
    else:
        plt.show()
