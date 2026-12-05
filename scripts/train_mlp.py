from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_TRAIN = PROJECT_ROOT / "data" / "processed" / "features_train.csv"
FEATURES_TEST = PROJECT_ROOT / "data" / "processed" / "features_test.csv"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"
MLP_PATH = PROJECT_ROOT / "models" / "mlp.joblib"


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


def train_and_evaluate(
    *,
    hidden: tuple[int, ...] = (128, 64),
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
    X_full, y_full = load_split_csv(FEATURES_TRAIN)
    X_test, y_test = load_split_csv(FEATURES_TEST)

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

    # issues 26 a 18: Evaluación en validación y test oficial
    val_metrics = evaluate_split("Validación (15%)", y_val, predict(model, X_val_s, device))
    test_metrics = evaluate_split("Test oficial (80 audios)", y_test, predict(model, X_test_s, device))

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