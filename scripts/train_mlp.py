from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import hashlib
import json
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.extract_features import FEATURE_NAMES, LABEL_NAMES
from scripts.mlp import MLP
from scripts.scaler import scale_features

# ==================== INICIO APORTE: GRÁFICAS ====================
from scripts.plotting import (
    save_confusion_matrices,
    save_history_csv,
    save_training_curves,
)
# ==================== FIN APORTE: GRÁFICAS =======================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_TRAIN = PROJECT_ROOT / "data" / "processed" / "features_train.csv"
FEATURES_TEST = PROJECT_ROOT / "data" / "processed" / "features_test.csv"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"
MLP_PATH = PROJECT_ROOT / "models" / "mlp.joblib"

# ==================== INICIO APORTE: GRÁFICAS ====================
FIGURES_DIR = PROJECT_ROOT / "models" / "figures"
# ==================== FIN APORTE: GRÁFICAS =======================

from scripts.extract_features import (
    CSV_COLUMNS,
    FEATURE_NAMES,
    FEATURE_NAMES_SHA256,
    LABEL_NAMES,
)

EXTRACTION_MANIFEST = PROJECT_ROOT / "data" / "processed" / "extraction_manifest.json"
EXPECTED_ROWS = {"train": 2628, "test": 80}
EXPECTED_TRAIN_COUNTS = {"guitar": 700, "drum": 700, "violin": 700, "piano": 528}


def load_split_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    X = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)
    return X, y


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    logits = model(torch.tensor(X, dtype=torch.float32, device=device))
    return logits.argmax(dim=1).cpu().numpy()


def evaluate_split(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    print(f"\n=== Resultados en {name} ===")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro-F1:        {metrics['f1_macro']:.4f}")
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4, zero_division=0))
    print("Matriz de confusión:\n", np.array(metrics["confusion_matrix"]))
    return metrics

# issue 19: verificar que el manifiesto exista, coincida en hash y esté publicado
def verify_manifest(split: str) -> None:
    """Verifica que el manifiesto exista, coincida en hash y esté publicado."""
    if not EXTRACTION_MANIFEST.is_file():
        raise FileNotFoundError(f"Falta el manifiesto del contrato: {EXTRACTION_MANIFEST}")

    manifest = json.loads(EXTRACTION_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("feature_names_sha256") != FEATURE_NAMES_SHA256:
        raise ValueError("El SHA-256 de FEATURE_NAMES en el manifiesto no coincide con el contrato.")

    split_info = manifest.get(split)
    if not split_info or not split_info.get("published"):
        raise ValueError(f"El split '{split}' no figura como publicado en {EXTRACTION_MANIFEST.name}.")

def load_verified_split(path: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carga un CSV de características y verifica automáticamente el contrato (issue #19)."""
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo del split '{split}': {path}")

    verify_manifest(split)

    df = pd.read_csv(path)

    if tuple(df.columns) != CSV_COLUMNS:
        raise ValueError(f"[{split}] Las columnas del CSV no coinciden con CSV_COLUMNS del contrato.")

    # numero de filas esperado
    expected_n = EXPECTED_ROWS[split]
    if len(df) != expected_n:
        raise ValueError(f"[{split}] Se esperaban {expected_n} filas, pero hay {len(df)}.")

    # nombnres de archivo nulos o duplicados
    if df["filename"].isna().any() or df["filename"].duplicated().any():
        raise ValueError(f"[{split}] Hay nombres de archivo nulos o duplicados.")

    # etiquetas válidas y consistencia entre 'label' y 'label_name'
    valid_labels = set(range(len(LABEL_NAMES)))
    if not set(df["label"].unique()).issubset(valid_labels):
        raise ValueError(f"[{split}] Se encontraron etiquetas fuera de {valid_labels}.")

    expected_names = df["label"].map(lambda idx: LABEL_NAMES[int(idx)])
    if not (df["label_name"] == expected_names).all():
        raise ValueError(f"[{split}] Inconsistencia entre 'label' y 'label_name'.")

    # conteo por clase en el split de entrenamiento
    if split == "train":
        counts = dict(Counter(df["label_name"]))
        if counts != EXPECTED_TRAIN_COUNTS:
            raise ValueError(f"[train] Conteo por clase {counts} != {EXPECTED_TRAIN_COUNTS}.")

    # características NaN o Inf
    X = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError(f"[{split}] Las características contienen valores NaN o Inf.")

    y = df["label"].to_numpy(dtype=np.int64)
    filenames = df["filename"].to_numpy(dtype=str)
    return X, y, filenames

def train_and_evaluate(
    *,
    hidden: tuple[int, ...] = (4,),
    p_drop: float = 0.3,
    lr: float = 1e-3,
    batch_size: int = 64,
    max_epochs: int = 100,
    patience: int = 12,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # issue 20: cargar datos de FEATURES_TRAIN y FEATURES_TEST, dividir FEATURES_TRAIN en train/val (85%/15%) con stratify=y_full y random_state=seed
    X_full, y_full, _ = load_verified_split(FEATURES_TRAIN, "train")
    X_test, y_test, test_filenames = load_verified_split(FEATURES_TEST, "test")

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.15, stratify=y_full, random_state=seed
    )

    # issue 21: escalar características y guardar el escalador en models/scaler.joblib
    X_train_s, X_val_s, X_test_s = scale_features(X_train, X_val, X_test, SCALER_PATH)

    # issue 25: pesos por muestra para manejar el desbalanceo de piano 
    sample_weights = compute_sample_weight("balanced", y_train).astype(np.float32)

    train_ds = TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(sample_weights, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # issues 22 y 23: Modelo, pérdida sin reducción (para aplicar sample_weight) y Adam
    model = MLP(in_dim=len(FEATURE_NAMES), hidden=hidden, n_classes=len(LABEL_NAMES), p_drop=p_drop).to(device)
    criterion = nn.CrossEntropyLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    wait = 0

    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)

    # ==================== INICIO APORTE: GRÁFICAS ====================
    # Historial por época para las curvas de pérdida/accuracy y el resumen.
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    X_train_t = torch.tensor(X_train_s, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    w_train_t = torch.tensor(sample_weights, dtype=torch.float32, device=device)
    # ==================== FIN APORTE: GRÁFICAS =======================

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb, wb in train_loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            optimizer.zero_grad()
            loss = (criterion(model(xb), yb) * wb).mean()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).mean().item()

        # ==================== INICIO APORTE: GRÁFICAS ====================
        # El modelo ya está en modo eval: se registra la pérdida (con los mismos
        # pesos de muestra del entrenamiento) y la accuracy de train/validación.
        with torch.no_grad():
            train_logits = model(X_train_t)
            train_loss = (criterion(train_logits, y_train_t) * w_train_t).mean().item()
            train_acc = (
                (train_logits.argmax(dim=1) == y_train_t).float().mean().item()
            )
            val_acc = (model(X_val_t).argmax(dim=1) == y_val_t).float().mean().item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        # ==================== FIN APORTE: GRÁFICAS =======================

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping en época {epoch} (mejor val_loss={best_val_loss:.4f})")
                break

    model.load_state_dict(best_state)

    # ==================== INICIO APORTE: GRÁFICAS ====================
    # Predicciones calculadas una sola vez y reutilizadas para las métricas
    # y las matrices de confusión.
    val_pred = predict(model, X_val_s, device)
    test_pred = predict(model, X_test_s, device)

    # issues 26 a 28: Evaluación en validación y test oficial
    val_metrics = evaluate_split("Validación (15%)", y_val, val_pred)
    test_metrics = evaluate_split("Test oficial (80 audios)", y_test, test_pred)

    # Resumen de toda la evolución y figuras para el reporte.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    summary_metrics = {
        "Epochs": len(history["val_loss"]),
        "Best epoch": best_epoch,
        "Best val loss": float(min(history["val_loss"])),
        "Val accuracy": float(val_metrics["accuracy"]),
        "Test accuracy": float(test_metrics["accuracy"]),
    }

    save_history_csv(history, FIGURES_DIR / "training_history.csv")
    (FIGURES_DIR / "training_history.json").write_text(
        json.dumps(
            {"history": history, "summary": summary_metrics},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    save_training_curves(history, best_epoch, FIGURES_DIR, summary_metrics)
    save_confusion_matrices(
        y_val,
        val_pred,
        LABEL_NAMES,
        "Validation (15%)",
        FIGURES_DIR / "confusion_matrix_validation",
    )
    save_confusion_matrices(
        y_test,
        test_pred,
        LABEL_NAMES,
        "Official test (80 audios)",
        FIGURES_DIR / "confusion_matrix_test",
    )
    print(f"\nFiguras e historial guardados en: {FIGURES_DIR}")
    # ==================== FIN APORTE: GRÁFICAS =======================

    # issue 30: guardar modelo + configuración en models/mlp.joblib
    MLP_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": {
                "in_dim": len(FEATURE_NAMES),
                "hidden": hidden,
                "n_classes": len(LABEL_NAMES),
                "p_drop": p_drop,
                "lr": lr,
                "batch_size": batch_size,
                "seed": seed,
            },
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        MLP_PATH,
    )
    print(f"\nModelo guardado en: {MLP_PATH}")

if __name__ == "__main__":
    train_and_evaluate()