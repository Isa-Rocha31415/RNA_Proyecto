# scripts/preprocessing.py

from pathlib import Path
import joblib

from sklearn.preprocessing import StandardScaler


def scale_features(X_train, X_val, X_test, scaler_path):

    scaler = StandardScaler()

    # Ajustar eentrenamiento
    X_train_scaled = scaler.fit_transform(X_train)

    # Aplicar la misma transformación
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Guardar escalador
    scaler_path = Path(scaler_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, scaler_path)

    return X_train_scaled, X_val_scaled, X_test_scaled