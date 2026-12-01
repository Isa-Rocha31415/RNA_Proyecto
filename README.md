# instrument-mlp 🎸🥁🎻🎹
**Musical Instrument Identification from Audio Tracks using a Multilayer Perceptron**
Universidad de Guanajuato · DICIS · Redes Neuronales Artificiales 2026_S2 ·
Prof. Raúl E. Sánchez Yáñez · Exercise 1130.

## Team
| Member | Role | GitHub |
|---|---|---|
| María Isabel Rocha Vargas | Features + coordinación de entrega | @USER1 |
| Angel Rafael Lopez Hernandez | Features + figuras/slides | @USER2 |
| Jessica Almendra Cervera Martinez | MLP + métricas/ensayo | @USER3 |
| Rodolfo Antonio Ponce de León Alvarez | MLP + formato IEEE | @USER4 |

## Pipeline
audio → mono 22.05 kHz (≤30 s) → STFT (Hamming) → MFCC(13)+centroid+rolloff
→ stats (mean/std/min/max) → vector 1D (60) → StandardScaler → **MLP** → 4 clases

## Quickstart
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python scripts/extract_features.py --selftest       # no necesita el dataset
    # Descarga (~7.25 GB): kaggle datasets download -d soumendraprasad/musical-instruments-sound-dataset -p data/raw --unzip
    python scripts/extract_features.py --strict         # genera data/processed/*.csv

## Issues / Project board
GitHub no importa CSV nativamente; usar el importador (requiere `gh auth login`):
    python scripts/create_issues.py --repo USER/instrument-mlp --start 2026-12-01 \
        --users isabel=USER1,angel=USER2,jess=USER3,rodolfo=USER4

## Plan (6 días)
| Milestone | Fecha | Entregable |
|---|---|---|
| M0 Setup | 1 dic | repo + entorno + datos + contrato v1.0 |
| M1 Features | 3 dic | features_train/test.csv validados |
| M2 Modelo | 4 dic | MLP entrenado, F1 + matriz de confusión |
| M3 Reporte | 5 dic | reporte IEEE en inglés (IMRAD) |
| M4 Presentación y Entrega | 6 dic | slides (apéndice), ensayo 15 min, envío |

## Rúbrica (10 puntos) → issues
On-time→#43 · Format→#39,#41 · Content→#31–38 · Team→todos · English→#31–40,#42 ·
Problem→#32 · Method→#33–35 · Test→#26–28 · Results→#36–37 · References→#38

## Troubleshooting
- `ImportError: Numba needs NumPy 1.26 or less` → `pip install -U numba llvmlite`
  (o fijar `numpy==1.26.4`). Suele pasar con numpy 2.x + numba viejo.
- MP3 que no cargan → `pip install -U soundfile` o instalar ffmpeg.

## Credits / License
Dataset: Soumendra Prasad Mohanty, *Musical Instrument's Sound Dataset*, Kaggle,
CC0 Public Domain. Features: McFee et al., *librosa: Audio and music signal
analysis in Python*, SciPy 2015. Código del proyecto: MIT.