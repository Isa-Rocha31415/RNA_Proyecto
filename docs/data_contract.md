# Contrato de datos v1.0 — Features ↔ MLP

| Campo | Valor |
|---|---|
| Versión | 1.0 (borrador para aprobación) |
| Estado | Borrador; se congela al aprobar el issue #4 |
| Última revisión | 2026-12-02 |
| Alcance | Extracción de features de audio e interfaz con el MLP |
| Issues relacionados | #4 (contrato), #11 (v1.1), #15 (QA) |

> **Regla de cambio.** Una vez congelado, cualquier cambio de columnas, orden,
> parámetros, rutas o split requiere PR aprobado por los 4 integrantes y bump
> de versión (v1.1). Los CSV se reextraen y se repite la QA. Nunca cambiar en
> silencio.

## 0. Rutas y convenciones

Todos los paths son relativos a la raíz del repositorio.

| Variable | Ruta | Notas |
|---|---|---|
| `RAW_ROOT` | `dataset/data/` | Salida de `dataset/Musical_instruments.py` (kagglehub); ignorada por git. |
| `PROCESSED_ROOT` | `data/processed/` | Artefactos de features; se crea en M1. |
| `MODELS_ROOT` | `models/` | Scaler y modelo del equipo de modelado. |

> El borrador hablaba de `data/raw/`; se corrige a `dataset/data/`, que es la
> ruta que produce el script de descarga y la que usa el EDA. No mover la
> carpeta raw sin actualizar el script y este contrato.

## 1. Fuente de datos y snapshot

- Kaggle: `soumendraprasad/musical-instruments-sound-dataset` (Soumendra Prasad
  Mohanty).
- Licencia: **CC0 1.0 Universal (Public Domain)**.
- Descarga: `python dataset/Musical_instruments.py` → `RAW_ROOT`.
- El snapshot de v1.0 queda identificado en el manifest por: fecha de descarga,
  handle de Kaggle, conteo de archivos y SHA-256 de `Metadata_Train.csv` y
  `Metadata_Test.csv`. Si Kaggle cambia, se actualiza el contrato; no se
  reemplaza el dataset en silencio.

### 1.1 Estructura observada

```text
dataset/data/
├── Metadata_Train.csv
├── Metadata_Test.csv
├── Train_submission/
│   └── Train_submission/*.wav
└── Test_submission/
    └── Test_submission/*.wav
```

La carpeta de audio puede venir anidada. El extractor debe localizar los `.wav`
de forma recursiva bajo la carpeta del split y verificar que cada `FileName`
aparezca **exactamente una vez**. Si aparece cero o más de una vez, es error.

### 1.2 Metadatos y conteos

| Archivo | Columnas | Filas | Uso |
|---|---|---|---|
| `Metadata_Train.csv` | `FileName`, `Class` | 2628 | Etiqueta del train |
| `Metadata_Test.csv` | `FileName`, `Class` | 80 | Etiqueta del test |

| Split | guitar | drum | violin | piano | Total |
|---|---:|---:|---:|---:|---:|
| Train | 700 | 700 | 700 | 528 | **2628** |
| Test | 20 | 20 | 20 | 20 | **80** |

`FileName` es el nombre base exacto del archivo (sin ruta). La clase **no** se
infiere del nombre del archivo ni de la carpeta contenedora: se toma de la
columna `Class` del metadata correspondiente.

## 2. Preprocesamiento de audio (idéntico en train y test)

### 2.1 Carga

```python
y, sr = librosa.load(
    path,
    sr=22050,
    mono=True,
    duration=30.0,
    res_type="soxr_hq",
)
```

| Parámetro | Valor |
|---|---|
| Canales | mono (si el archivo es estéreo, `librosa` promedia canales) |
| Sample rate | 22050 Hz |
| Duración | primeros 30 s como máximo (`duration=30.0`) |
| Duración mínima | 0.5 s; si `len(y) / sr < 0.5`, se rechaza y registra |
| Normalización de amplitud | ninguna (ni pico ni RMS) |
| Trimming de silencio | **NO** en v1.0 (limitación documentada) |
| Denoising / augmentación | **NO** en v1.0 |

`librosa.load` devuelve `float32`; los estadísticos se convierten a `float64`
antes de escribir el CSV. Si el archivo no se puede leer o contiene NaN/Inf, se
rechaza con motivo explícito. No se rellena audio corto con ceros (el único
padding permitido es el de `center=True` en la STFT).

### 2.2 STFT

```python
S = np.abs(librosa.stft(
    y,
    n_fft=2048,
    hop_length=512,
    win_length=2048,
    window="hamming",
    center=True,
    pad_mode="constant",
))
```

`S` es la **magnitud** de la STFT (no potencia), con forma `(1025, T)`.
Se calcula una sola vez y se reutiliza para `centroid` y `rolloff`.

### 2.3 MFCC

```python
mfcc = librosa.feature.mfcc(
    y=y,
    sr=22050,
    n_mfcc=13,
    dct_type=2,
    norm="ortho",
    lifter=0,
    mel_norm="slaney",
    n_fft=2048,
    hop_length=512,
    win_length=2048,
    window="hamming",
    center=True,
    pad_mode="constant",
    power=2.0,
    n_mels=128,
    fmin=0.0,
    fmax=11025.0,   # sr / 2
    htk=False,
)
```

Se usan los defaults de `librosa 0.11.0` para `power_to_db`
(`ref=1.0`, `top_db=80.0`). No se usa `ref=np.max` ni se normaliza cada archivo.

### 2.4 Centroide y rolloff

```python
centroid = librosa.feature.spectral_centroid(S=S, sr=22050, freq=None)[0]
rolloff = librosa.feature.spectral_rolloff(
    S=S, sr=22050, freq=None, roll_percent=0.85
)[0]
```

Ambos se calculan sobre la misma magnitud `S` de la STFT.

### 2.5 Estadísticos temporales

Para cada uno de los 15 descriptores se calculan 4 estadísticos sobre el eje de
frames:

```python
mean = np.mean(x, dtype=np.float64)
std  = np.std(x, dtype=np.float64, ddof=0)
min  = np.float64(np.min(x))
max  = np.float64(np.max(x))
```

`ddof=0` (desviación poblacional), **no** el default de pandas (`ddof=1`).
No se calculan deltas de MFCC, no se aplica CMVN y no se normaliza por archivo.

Las versiones de `librosa`, `numpy`, `soundfile` y `pandas` se registran en el
manifest. Actualizar una de estas versiones requiere reextracción y nueva QA;
no se acepta un CSV generado con otra versión sin documentarlo.

## 3. Etiquetas

Mapping fijo: **0=guitar, 1=drum, 2=violin, 3=piano**. No usar un
`LabelEncoder` que asigne IDs por orden alfabético; este mapping es el contrato.

| `label` | `label_name` | Alias aceptados (normalizados) |
|---:|---|---|
| 0 | `guitar` | `guitar`, `guitar_sound`, `sound_guiatr`, `sound_guitar` |
| 1 | `drum` | `drum`, `drum_souund`, `sound_drum`, `drum_sound` |
| 2 | `violin` | `violin`, `violin_sound`, `sound_violin` |
| 3 | `piano` | `piano`, `piano_sound`, `sound_piano` |

Normalización del valor de `Class`:

1. `str(valor).strip().lower()`.
2. Reemplazar espacios y guiones por `_`; colapsar `_` repetidos.
3. Buscar el resultado en la tabla de alias.
4. Si no está en la tabla: **error explícito**; no se adivina la clase.

> El borrador usaba `gui*`→guitar, pero eso no matchea `Sound_Guiatr` porque el
> string empieza con `Sound_`. Por eso se usa una tabla explícita de alias.
> Tampoco se usa el nombre del archivo para etiquetar: `rock_1_100BPM.wav` es
> guitarra y `phaze-giant-bass-69687.wav` es drum.
- **Train (v1.1):** etiqueta = clase canónica de la **carpeta contenedora inmediata**
  del WAV (`Guitar_Sound`, `Drum_Souund`, `Violin_Sound`, `Piano_Sound`), normalizada
  con la tabla de alias de esta sección. El árbol puede estar anidado (§1.1); solo
  el nombre de la carpeta padre directa del WAV determina la clase.
- `Metadata_Train.csv` **deja de ser fuente de etiquetas** y se usa únicamente como
  cross-check: sus discrepancias (filas faltantes, `FileName` duplicados, clases en
  desacuerdo) se registran en `extraction_manifest.json` y NUNCA causan rechazos.
- **Test:** sin cambios — etiqueta = `Class` de `Metadata_Test.csv` para ese `FileName`.
- Rechazos de train solo por audio (`AudioLoadError`) o carpeta padre no reconocida.
## 4. Features (60 columnas, orden EXACTO)

15 descriptores × 4 estadísticos temporales (`mean`, `std`, `min`, `max`) = 60.

| # | Descriptor | Fuente | Unidad |
|---:|---|---|---|
| 1–13 | `mfcc_01` … `mfcc_13` | `librosa.feature.mfcc(..., n_mfcc=13)` | adimensional |
| 14 | `centroid` | `librosa.feature.spectral_centroid` | Hz |
| 15 | `rolloff` | `librosa.feature.spectral_rolloff(roll_percent=0.85)` | Hz |

Nombres: `{descriptor}_{stat}`. Orden: descriptor (mfcc_01→mfcc_13, centroid,
rolloff) × stat (mean, std, min, max).

```text
mfcc_01_mean, mfcc_01_std, mfcc_01_min, mfcc_01_max,
mfcc_02_mean, mfcc_02_std, mfcc_02_min, mfcc_02_max,
mfcc_03_mean, mfcc_03_std, mfcc_03_min, mfcc_03_max,
mfcc_04_mean, mfcc_04_std, mfcc_04_min, mfcc_04_max,
mfcc_05_mean, mfcc_05_std, mfcc_05_min, mfcc_05_max,
mfcc_06_mean, mfcc_06_std, mfcc_06_min, mfcc_06_max,
mfcc_07_mean, mfcc_07_std, mfcc_07_min, mfcc_07_max,
mfcc_08_mean, mfcc_08_std, mfcc_08_min, mfcc_08_max,
mfcc_09_mean, mfcc_09_std, mfcc_09_min, mfcc_09_max,
mfcc_10_mean, mfcc_10_std, mfcc_10_min, mfcc_10_max,
mfcc_11_mean, mfcc_11_std, mfcc_11_min, mfcc_11_max,
mfcc_12_mean, mfcc_12_std, mfcc_12_min, mfcc_12_max,
mfcc_13_mean, mfcc_13_std, mfcc_13_min, mfcc_13_max,
centroid_mean, centroid_std, centroid_min, centroid_max,
rolloff_mean, rolloff_std, rolloff_min, rolloff_max
```

Checksum de los nombres (solo las 60 features, sin `filename`, `label` ni
`label_name`; sin espacios ni saltos de línea, unidos por coma):

```text
sha256(",".join(feature_names)) = 9fa18b2a383895d1efe394f77176c860480dffb30f4c306593033f229cae3528
```

El manifest guarda este hash. Si cambia el orden o un nombre, la QA falla.

## 5. Archivos de salida (`data/processed/`)

| Archivo | Forma | Contenido |
|---|---|---|
| `features_train.csv` | 2628 × 63 | `filename,label,label_name` + 60 features |
| `features_test.csv` | 80 × 63 | ídem |
| `extraction_manifest.json` | — | Parámetros, versiones, conteos, rechazos y hashes |

Las formas son exactas **solo** si la corrida `--strict` termina con 0 rechazos.
Si hay rechazos, no se publican los CSV (ver §5.3).

### 5.1 Esquema del CSV

| # | Columna | Tipo | Regla |
|---:|---|---|---|
| 1 | `filename` | string | `FileName` exacto del metadata; sin ruta; único en el split |
| 2 | `label` | entero | 0, 1, 2 o 3 |
| 3 | `label_name` | string | `guitar`, `drum`, `violin` o `piano` |
| 4–63 | features | `float64` | Orden exacto del §4 |

Formato: UTF-8, coma, con header, `index=False`, `lineterminator="\n"` y
`float_format="%.17g"` para preservar `float64` y permitir reproducibilidad.
Filas ordenadas por `filename` ascendente usando el orden de strings de Python
(código Unicode; no “natural sort”). No se agrega columna de índice.

### 5.2 `extraction_manifest.json`

Debe incluir como mínimo:

```json
{
  "contract_version": "1.0",
  "generated_at_utc": "2026-12-02T00:00:00Z",
  "status": "ok",
  "dataset": {
    "handle": "soumendraprasad/musical-instruments-sound-dataset",
    "license": "CC0-1.0",
    "raw_root": "dataset/data",
    "metadata_sha256": {"train": "...", "test": "..."}
  },
  "params": {
    "sr": 22050,
    "duration": 30.0,
    "min_duration": 0.5,
    "n_fft": 2048,
    "hop_length": 512,
    "win_length": 2048,
    "window": "hamming",
    "n_mfcc": 13,
    "n_mels": 128,
    "roll_percent": 0.85,
    "stats": ["mean", "std", "min", "max"],
    "std_ddof": 0
  },
  "versions": {
    "python": "...",
    "librosa": "0.11.0",
    "numpy": "...",
    "soundfile": "...",
    "pandas": "..."
  },
  "counts": {
    "train": {"total": 2628, "by_class": {"guitar": 700, "drum": 700, "violin": 700, "piano": 528}},
    "test": {"total": 80, "by_class": {"guitar": 20, "drum": 20, "violin": 20, "piano": 20}}
  },
  "rejected": [],
  "feature_names_sha256": "9fa18b2a383895d1efe394f77176c860480dffb30f4c306593033f229cae3528",
  "outputs": {
    "features_train_sha256": "...",
    "features_test_sha256": "..."
  }
}
```

`status` es `"ok"` solo si `rejected` está vacío y las formas son exactas. Cada
elemento de `rejected` debe tener `{split, filename, reason}`. El timestamp no
afecta la reproducibilidad de los CSV.

El manifest debe registrar **todos** los parámetros del §2 (incluidos `mono`,
`res_type`, `pad_mode`, `fmin`, `fmax`, `power`, `dct_type`, `norm`, `lifter`,
`mel_norm`, `ref` y `top_db`), no solo los del ejemplo.

### 5.3 Modo `--strict`

- Cualquier archivo rechazado → código de salida distinto de 0.
- No se publican CSV ni manifest final si hay rechazos (escritura atómica:
  primero a temporal, luego rename).
- La QA solo acepta una corrida `--strict` con `rejected: []`.

El CSV contiene las features en escala original. **La normalización NO ocurre
aquí**; es responsabilidad del equipo de modelado (§6).

## 6. Interfaz y responsabilidades del equipo modelo

### 6.1 Split de validación sin fuga

1. Separar el train en `train_fit` (85%) y `val` (15%), estratificado por
   `label`, `random_state=42`.
2. Ajustar `StandardScaler` **solo** con las 60 features de `train_fit`.
3. Entrenar y seleccionar hiperparámetros/pesos usando `train_fit` y `val`.
4. Congelar hiperparámetros, pesos de muestra (balance) y arquitectura.
5. Reajustar el scaler con el **100% del train** y entrenar el modelo final con
   el 100% del train, usando la configuración congelada.
6. Evaluar el test oficial **una sola vez** con el modelo y scaler finales.

El scaler de validación nunca se ajusta con `val` ni con test. El scaler final
nunca se ajusta con test.

### 6.2 Escalado

- `StandardScaler(with_mean=True, with_std=True)` sobre las 60 features.
- El scaler se ajusta solo con train; nunca con test ni con train+test.
- No se escalan `filename`, `label` ni `label_name`.
- Guardar el scaler final en `models/scaler.joblib` y verificar
  `feature_names_in_` contra el orden del §4.
- No imputar valores: la QA exige 0 NaN/Inf antes de escalar.

### 6.3 Modelo

- Entrada: matriz `(n, 60)` `float64` en el orden exacto del §4. El modelo no
  recibe `filename` ni `label_name` como features.
- Salida: 4 clases (0, 1, 2, 3). `predict_proba` debe tener columnas en ese
  orden (`classes_ == [0, 1, 2, 3]`).
- `random_state=42` para reproducibilidad. Guardar el modelo final en
  `models/mlp.joblib`.
- **Desbalance:** `MLPClassifier` de scikit-learn **no** tiene `class_weight`.
  Para evaluar el balance usar
  `sample_weight=compute_sample_weight("balanced", y_train)` en `fit`
  (`sklearn.utils.class_weight`). Los pesos se calculan solo con las etiquetas
  del conjunto que se está ajustando (nunca con `val` ni con test). Comparar
  con y sin pesos y elegir por macro-F1 en validación.
- Si se usa early stopping, debe evaluarse con el split de validación del §6.1;
  el test nunca se usa para detener el entrenamiento. Para el modelo final
  reentrenado con el 100% del train, desactivar `early_stopping` y usar las
  épocas/hiperparámetros ya congelados (el `val` quedó incluido en ese 100%).

### 6.4 Métricas y uso del test

- Métrica principal: **macro-F1**. Reportar también balanced accuracy,
  precisión/recall/F1 por clase y matriz de confusión. La accuracy sola no es
  suficiente por el desbalance de piano (528 vs 700).
- El test oficial (80) se usa **una sola vez**, con el modelo congelado. No se
  usa para elegir features, scaler, hiperparámetros, pesos ni umbral.
- Registrar en `models/training_manifest.json`: git commit, versiones, seed,
  hiperparámetros, pesos usados, hashes de scaler/modelo y métricas de
  validación/test.

## 7. Criterios de aceptación (QA, issue #15)

La QA se ejecuta sobre los CSV publicados por una corrida `--strict`.

| ID | Check | Criterio |
|---|---|---|
| QA-01 | Conteos raw | Train 2628 (700/700/700/528); test 80 (20/20/20/20) |
| QA-02 | Metadata | Hashes del manifest coinciden; cada `FileName` existe exactamente una vez; no hay `.wav` sin fila ni filas sin `.wav`; todos los alias son conocidos |
| QA-03 | Esquema | 63 columnas en el orden exacto; 2628 y 80 filas; sin columna de índice |
| QA-04 | Tipos | `filename`/`label_name` string; `label` entero en {0,1,2,3}; 60 features `float64` |
| QA-05 | Finitud | 0 NaN/Inf en las 60 features; `filename`/`label_name` no vacíos |
| QA-06 | Duplicados | 0 `filename` duplicados en cada split; 0 filas duplicadas exactas; 0 solapamiento train/test por `filename` y por SHA-256 de los bytes del archivo |
| QA-07 | Constantes | 0 columnas constantes en train (`nunique() == 1`); reportar el mismo chequeo en test |
| QA-08 | Nombres/orden | Header del CSV == lista del §4; `feature_names_sha256` == `9fa18b2a383895d1efe394f77176c860480dffb30f4c306593033f229cae3528` |
| QA-09 | Manifest | Campos completos; `counts` coincide con los CSV; `rejected: []`; `status: "ok"`; versiones registradas |
| QA-10 | Determinismo | Repetir `--strict` con el mismo raw produce los mismos hashes de `features_*.csv` |
| QA-11 | Rangos | `centroid_*` y `rolloff_*` en `[0, 11025]` Hz; valores finitos |
| QA-12 | Modelo | Scaler ajustado solo con train; test evaluado una sola vez; métricas y artefactos registrados |

Si QA-06 falla por solapamiento train/test, **no se congela v1.0**: se documenta
en el issue #4 y se decide si se elimina la fila del train (actualizando el
conteo esperado) o se consigue un test limpio. El test oficial no se modifica
en silencio.

## 8. Fuera de v1.0

ZCR, RMS, spectral bandwidth/contrast, chroma, spectral flux, tempogram,
trimming de silencio, denoising, source separation, augmentación, CMVN,
normalización por archivo, selección de features/PCA, oversampling/SMOTE,
re-split o rebalanceo manual de train/test, y cualquier columna nueva o cambio
de orden.

Todo esto requiere v1.1 (issue #11), reextracción y nueva QA. No se agregan
columnas “extra” al CSV v1.0.

## 9. Registro de cambios

| Versión | Fecha | Cambio |
|---|---|---|
| 1.0-draft | 2026-12-02 | Revisión del borrador: rutas raw corregidas; etiquetas desde metadata y tabla de alias; parámetros exactos de carga/STFT/MFCC; lista completa de 60 features + hash; contrato del manifest y modo `--strict`; protocolo sin fuga para scaler/validación; corrección de `class_weight` → `sample_weight`; QA ampliada |
- **Cambio (§3, §1.2):** etiquetas de train desde la carpeta contenedora inmediata;
  `Metadata_Train.csv` degradado a cross-check registrado en el manifest.
- **Evidencia (auditoría 2026-12-04, rama `caracteristicas`):** metadata con 2629 filas
  (esperadas 2628); 700 `FileName` duplicados en 1401 filas (700 Sound_Drum + 700
  Sound_Violin + 1 Sound_Piano; `loop-16247.wav` ×3, `DRUM_SOUND (51).wav` ×2); las
  filas Sound_Violin referencian nombres de drum → 700 WAV de violín sin fila;
  Sound_Piano con 529 filas (1 extra). Disco: 2628 WAV únicos (700/700/700/528 por
  carpeta). Bajo v1.0: processed=1228, rejected=1401, CSV no publicado (§5.3).
- **Impacto:** solo el path de train en `main.py`. Esquema de 60 features, orden de
  columnas, hash `9fa18b2a…cae3528` y path de test SIN CAMBIOS. Datos raw intactos.
  Requiere re-extracción de train + QA (#15).