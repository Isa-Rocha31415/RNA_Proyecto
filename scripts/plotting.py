# ==================== INICIO APORTE: GRÁFICAS ====================
"""Figuras de entrenamiento y evaluación del clasificador de instrumentos.

Este módulo solo genera archivos de imagen y un CSV con el historial del
entrenamiento. No entrena, no modifica el modelo y no altera los datos.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # Backend sin ventana: funciona en servidores y CI.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def save_training_curves(
    history: Mapping[str, Sequence[float]],
    best_epoch: int,
    output_dir: Path,
    summary_metrics: Mapping[str, float | int] | None = None,
) -> list[Path]:
    """Guarda las curvas individuales y una figura resumen de todo el entrenamiento.

    Args:
        history: Diccionario con las listas ``train_loss``, ``val_loss``,
            ``train_acc`` y ``val_acc`` (una entrada por época).
        best_epoch: Época con la menor pérdida de validación (1-based).
        output_dir: Carpeta donde se escribirán las imágenes.
        summary_metrics: Métricas opcionales para el recuadro de resumen.

    Returns:
        Rutas de las tres imágenes generadas.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["train_loss"]) + 1))
    generated_paths = [
        _save_metric_curve(
            epochs=epochs,
            train_values=history["train_loss"],
            val_values=history["val_loss"],
            ylabel="Cross-entropy loss",
            title="Training and validation loss",
            best_epoch=best_epoch,
            output_path=output_dir / "loss_curve.png",
        ),
        _save_metric_curve(
            epochs=epochs,
            train_values=history["train_acc"],
            val_values=history["val_acc"],
            ylabel="Accuracy",
            title="Training and validation accuracy",
            best_epoch=best_epoch,
            output_path=output_dir / "accuracy_curve.png",
            y_limits=(0.0, 1.05),
        ),
        _save_training_summary(
            epochs=epochs,
            history=history,
            best_epoch=best_epoch,
            output_path=output_dir / "training_summary.png",
            summary_metrics=summary_metrics,
        ),
    ]
    return generated_paths


def save_history_csv(
    history: Mapping[str, Sequence[float]],
    output_path: Path,
) -> Path:
    """Guarda una fila por época con las métricas de entrenamiento y validación."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_epoch = int(np.argmin(history["val_loss"])) + 1
    epochs = range(1, len(history["train_loss"]) + 1)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "is_best"]
        )
        for index, epoch in enumerate(epochs):
            writer.writerow(
                [
                    epoch,
                    f"{history['train_loss'][index]:.6f}",
                    f"{history['val_loss'][index]:.6f}",
                    f"{history['train_acc'][index]:.6f}",
                    f"{history['val_acc'][index]:.6f}",
                    int(epoch == best_epoch),
                ]
            )
    return output_path


def save_confusion_matrices(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    title: str,
    output_prefix: Path,
) -> list[Path]:
    """Guarda la matriz de confusión en conteos y normalizada por fila.

    Args:
        y_true: Etiquetas reales.
        y_pred: Etiquetas predichas.
        class_names: Nombres de las clases en el orden de las etiquetas.
        title: Título descriptivo del conjunto evaluado.
        output_prefix: Ruta base sin extensión; se añaden ``_counts`` y
            ``_normalized`` antes de ``.png``.

    Returns:
        Rutas de las dos imágenes generadas.
    """
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    labels = list(range(len(class_names)))
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    normalized = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    counts_path = output_prefix.with_name(f"{output_prefix.name}_counts.png")
    normalized_path = output_prefix.with_name(f"{output_prefix.name}_normalized.png")

    _save_confusion_matrix_figure(
        matrix=counts,
        class_names=class_names,
        title=f"{title} — confusion matrix (counts)",
        values_format="d",
        output_path=counts_path,
    )
    _save_confusion_matrix_figure(
        matrix=normalized,
        class_names=class_names,
        title=f"{title} — confusion matrix (normalized by row)",
        values_format=".2f",
        output_path=normalized_path,
    )
    return [counts_path, normalized_path]


def _save_metric_curve(
    *,
    epochs: Sequence[int],
    train_values: Sequence[float],
    val_values: Sequence[float],
    ylabel: str,
    title: str,
    best_epoch: int,
    output_path: Path,
    y_limits: tuple[float, float] | None = None,
) -> Path:
    """Dibuja una curva de entrenamiento/validación y la guarda como PNG."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(epochs, train_values, label="Train", color="#1f77b4", linewidth=2)
    ax.plot(epochs, val_values, label="Validation", color="#ff7f0e", linewidth=2)
    ax.axvline(
        best_epoch,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.2,
        label=f"Best epoch ({best_epoch})",
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_training_summary(
    *,
    epochs: Sequence[int],
    history: Mapping[str, Sequence[float]],
    best_epoch: int,
    output_path: Path,
    summary_metrics: Mapping[str, float | int] | None,
) -> Path:
    """Dibuja pérdida y accuracy en dos paneles que comparten el eje X."""
    fig, (ax_loss, ax_acc) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(10, 8),
        sharex=True,
    )

    ax_loss.plot(
        epochs, history["train_loss"], label="Train", color="#1f77b4", linewidth=2
    )
    ax_loss.plot(
        epochs,
        history["val_loss"],
        label="Validation",
        color="#ff7f0e",
        linewidth=2,
    )
    ax_loss.axvline(
        best_epoch,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.2,
        label=f"Best epoch ({best_epoch})",
    )
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.set_title("Training summary: loss and accuracy across all epochs")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="best")

    ax_acc.plot(
        epochs, history["train_acc"], label="Train", color="#1f77b4", linewidth=2
    )
    ax_acc.plot(
        epochs,
        history["val_acc"],
        label="Validation",
        color="#ff7f0e",
        linewidth=2,
    )
    ax_acc.axvline(
        best_epoch,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.2,
        label=f"Best epoch ({best_epoch})",
    )
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(loc="best")

    if summary_metrics:
        summary_text = "\n".join(
            f"{label}: {value:.4f}" if isinstance(value, float) else f"{label}: {value}"
            for label, value in summary_metrics.items()
        )
        ax_loss.text(
            0.99,
            0.97,
            summary_text,
            transform=ax_loss.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox=dict(
                boxstyle="round",
                facecolor="white",
                alpha=0.85,
                edgecolor="#cccccc",
            ),
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_confusion_matrix_figure(
    *,
    matrix: np.ndarray,
    class_names: Sequence[str],
    title: str,
    values_format: str,
    output_path: Path,
) -> Path:
    """Dibuja una matriz de confusión con la escala de color azul."""
    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=list(class_names),
    )
    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=values_format,
        colorbar=True,
        xticks_rotation=30,
    )

    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ==================== FIN APORTE: GRÁFICAS =======================
