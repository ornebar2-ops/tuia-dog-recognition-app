# TP2 - Sistema de Detección y Clasificación de Razas de Perros

Pipeline completo de Computer Vision sobre el *70 Dog Breeds Image Dataset*:

**Embeddings → Búsqueda por similitud → Clasificación → Detección → Pipeline completo**

> 📄 El enunciado completo está en [ENUNCIADO.md](ENUNCIADO.md) (versión PDF: [Trabajo Práctico N°2.pdf](<Trabajo Práctico N°2.pdf>)).

**Integrantes:** Ornella Bartomioli · Sol Nahir Vera
**Materia:** IA 5.2 Computer Vision — TUIA, FCEIA (UNR)

**Notebooks en Colab:** [1-pre-processing](https://colab.research.google.com/drive/1lDTGiabjZPeyy5P7ua2uNS_rbzXWNnGO?usp=sharing) · [2-train](https://colab.research.google.com/drive/1zjO0rzNNxALSqhwH-qB2E8KZ_0Jx24zh?usp=sharing). También están commiteadas, ejecutadas y con salidas, en la raíz del repositorio.

## Objetivo del backend

API asincrónica en Python que permite:

- Búsqueda por similitud (`/search`): imagen consultada, Top-K imágenes similares y raza predicha.
- Clasificación supervisada (`/classify`): raza y score con el modelo entrenado seleccionado.
- Detección + clasificación (`/detect`): bounding boxes, raza y scores de confianza.
- Consulta del estado del procesamiento asincrónico (`/status/{job_id}`).
- Selección dinámica del modelo de embeddings (`/models` + campo `model` en `/search`).

La API responde `HTTP 202` con un `job_id` y luego permite consultar el resultado con estado:

```json
{
  "status": "done | inProgress | failed",
  "link": "url | none"
}
```

## Estructura

```text
tuia-dog-recognition-app/
├── 1-pre-processing.ipynb       # Parte 1: dataset, EDA, filtrado, conjunto independiente, augmentation y splits
├── 2-train.ipynb                # Etapa 2: entrenamiento, evaluación (incl. NDCG@10 de la Etapa 1) y comparación
├── ENUNCIADO.md                 # Enunciado completo del TP
├── docs/screenshots/            # Capturas de la app funcionando (ver sección "Validación end-to-end")
├── src/
│   ├── app/main.py              # App FastAPI + /health
│   ├── frontend/                # UI Gradio (una pestaña por etapa)
│   └── lib/
│       ├── api.py               # Endpoints /upload, /search, /classify, /detect, /status, /models, /files
│       ├── bootstrap.py         # Construcción de los servicios
│       ├── config.py            # Configuración vía .env
│       ├── preprocessing.py     # Preprocesamiento compartido (notebooks y app)
│       ├── data.py              # Carga de splits
│       ├── models/cnn_custom.py # Arquitectura de la CNN propia (Modelo B)
│       ├── evaluation/          # metrics.py (NDCG@k) y classification.py (métricas por clase)
│       ├── visualization/draw.py
│       ├── services/
│       │   ├── similarity_service.py   # Etapa 1
│       │   ├── classifier_service.py   # Etapa 2
│       │   ├── detection_service.py    # Etapa 3
│       │   └── task_manager.py
│       └── storage/             # Base vectorial: JSON o PostgreSQL + pgvector
├── scripts/                     # download_dataset.py, build_index.py, train_classifier.py
├── data/
│   ├── dataset/                 # Dataset (no se versiona)
│   └── splits/                  # splits.csv y class_names.json (sí se versionan)
├── models/                      # Checkpoints (.pth) y pesos de YOLO (no se versionan)
├── output/                      # Imágenes subidas y resultados (no se versiona)
├── requirements.txt
├── Dockerfile / Dockerfile.frontend / docker-compose.yml
└── .env.docker.example / .env.local.example
```

# Preparando el ambiente

## Requisitos

- Python 3.12
- Docker (Docker Desktop incluye Docker Compose)
- Git
- Cuenta de Kaggle (para descargar el dataset)

## Dataset

Dataset principal: [70 Dog Breeds Image Dataset (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/70-dog-breedsimage-data-set).

```bash
python scripts/download_dataset.py
```

Requiere [credenciales de Kaggle](https://www.kaggle.com/docs/api). Si no las tienen, descarguen el dataset manualmente desde Kaggle y descompriman `train/`, `valid/` y `test/` dentro de `data/dataset`.

Los splits finales (ya filtrados) están en `data/splits/`.

## Modelos

Los checkpoints no se versionan. Descárguenlos y guárdenlos en `models/`:

| Modelo | Archivo | Link (solo lectura) |
|---|---|---|
| Modelo A — ResNet18 fine-tuned | `models/resnet18_finetuned.pth` | [LINK] |
| Modelo B — CNN propia | `models/cnn_custom.pth` | [LINK] |

Cada `.pth` guarda el modelo completo con la lista de razas (`model.classes`). Los pesos de YOLO (`yolov8n.pt`) se descargan solos en el primer uso, en `models/`.

> El backend arranca aunque falten los checkpoints: `/health` informa cuáles encuentra en `models/`.

## Opción 1 - Corriendo dentro de Docker

Es la forma en que la cátedra evalúa el trabajo.

### 1. Construí y corré la aplicación

Ajustá `.env.docker.example` si hace falta (ver [Configuración](#configuración)) y corré:

```bash
docker compose build
docker compose up -d
```

Servicios: frontend en `http://localhost:8080`, backend en `http://localhost:8000` y PostgreSQL en `localhost:5432`.

### 2. Indexá la galería

Con el dataset en `data/dataset`, indexá el split de entrenamiento desde el contenedor del backend:

```bash
docker compose exec backend python /scripts/build_index.py --split train
```

La base entregada está indexada con el modelo `baseline` (2048 dimensiones).

## Opción 2 - Configurando el ambiente local

```bash
git clone https://github.com/ornebar2-ops/tuia-dog-recognition-app.git
cd tuia-dog-recognition-app
git checkout feature/tp2-razas-perros
```

Ambiente virtual con Python 3.12 (con [uv](https://docs.astral.sh/uv/getting-started/installation/) o `python3.12 -m venv .venv` y `pip`):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate          # Linux / Mac
# .venv\Scripts\Activate.ps1       # Windows (PowerShell)
uv pip install -r requirements.txt
cp .env.local.example src/.env
python scripts/download_dataset.py
docker compose up postgres -d      # solo si USE_PGVECTOR=true (por defecto)
```

Backend y frontend (en dos terminales, con el ambiente activo):

```bash
cd src && uvicorn app.main:app --reload --port 8000
cd src && uvicorn frontend.app:app --port 8080
```

Verificá: frontend `http://localhost:8080`, Swagger `http://localhost:8000/docs`, estado `http://localhost:8000/health`.

## Scripts provistos

Se ejecutan desde la raíz con el ambiente local activo (y PostgreSQL corriendo si `USE_PGVECTOR=true`):

```bash
python scripts/download_dataset.py                       # descarga el dataset
python scripts/build_index.py --split train              # indexa la galería
docker compose exec backend python /scripts/build_index.py --split train   # ídem, dentro de Docker
python scripts/train_classifier.py --model resnet18_finetuned              # entrena/evalúa localmente
```

## Configuración

No se hardcodean parámetros: todo va por `.env` (`.env.docker.example` / `.env.local.example`) y `src/lib/config.py`.

| Variable | Valor elegido | Para qué |
|---|---|---|
| `EMBEDDING_MODEL` | `baseline` | Embeddings de la búsqueda (ResNet50 ImageNet) |
| `EMBEDDING_DIM` | `2048` | Dimensión del embedding |
| `SIMILARITY_METRIC` | `cosine` | Métrica de similitud |
| `SIMILARITY_THRESHOLD` | `0.875` | Umbral para devolver `unknown` (0.669 si se usara `l2`) |
| `YOLO_MODEL` | `models/yolov8n.pt` | Detector |
| `YOLO_CONF_THRESHOLD` | [VALOR] | Confianza mínima del detector |
| `YOLO_DOG_CLASS_ID` | `16` | Clase `dog` de COCO |

Si cambian `EMBEDDING_DIM`, la tabla `embeddings` se recrea y se borran los registros: hay que reindexar. La base guarda los embeddings de **un modelo a la vez**.

## Endpoints

| Endpoint | Descripción |
|----------|-------------|
| `POST /upload` | Sube una imagen al servidor |
| `POST /search` | Etapa 1: búsqueda por similitud (acepta `model` y `top_k`) |
| `POST /classify` | Etapa 2: clasificación con el modelo entrenado (acepta `model`) |
| `POST /detect` | Etapa 3: detección + clasificación |
| `GET /status/{job_id}` | Estado del procesamiento asincrónico |
| `GET /models` | Modelos de embeddings disponibles |
| `GET /health` | Estado del backend y checkpoints encontrados |

# Pipeline

Todo el preprocesamiento (BGR→RGB, *letterbox* a 224×224 con relleno gris, normalización de ImageNet) vive en `src/lib/preprocessing.py` y se usa idéntico en las notebooks y en los servicios.

1. **Etapa 1 — Búsqueda por similitud** (`similarity_service.py`): `extract_embedding` usa ResNet50 preentrenada en ImageNet sin la capa de clasificación (2048 dimensiones, normalizadas L2). `search_similar_images` recupera los Top-K vecinos de la base vectorial y `predict_breed_from_neighbors` vota la raza ponderando por score; si el mejor score queda bajo `SIMILARITY_THRESHOLD`, devuelve `unknown`.
2. **Etapa 2 — Clasificación supervisada** (`classifier_service.py`): `train_classifier` entrena el modelo activo (Modelo A o B) guardando el mejor checkpoint según validación; `evaluate_classifier` calcula accuracy, precision, recall, specificity y F1 macro sobre `test`; `extract_custom_embedding` devuelve el embedding de la capa previa al clasificador.
3. **Etapa 3 — Detección y clasificación** (`detection_service.py`): `detect_dogs` usa YOLOv8n preentrenado en COCO (clase `dog`), filtrando por confianza; cada recorte pasa por `classify_detected_dog`, que devuelve la raza y la probabilidad softmax del modelo activo (Modelo A).

# Dataset

- **Dataset:** 9.346 imágenes, 70 razas, 224×224 RGB, licencia CC0 1.0. Splits originales: train 7.946 / valid 700 / test 700.
- **Filtrado (solo calidad técnica sobre `train`; embudo secuencial):**

| Regla | Descartadas |
|---|---|
| Archivos corruptos / resolución < 64 px | 0 / 0 |
| Fuga inter-split (dHash ≤ 4, se elimina la copia de `train`) | 104 |
| Duplicados internos de `train` (dHash ≤ 4) | 143 |
| Borrosas (varianza del Laplaciano, percentil 2 %) | 156 |
| Exposición / contraste extremos | 32 |
| **Total** | **435** |

- **Splits finales:** train 7.511 / valid 700 / test 700 (70 razas; 10 imágenes por raza en valid y test). Sin fuga de `train` hacia `valid`/`test`; quedan 10 pares Valid↔Test heredados del dataset original.
- **Conjunto independiente:** 125 imágenes fuera del dataset (`clean` 100 en 25 razas × 4, `complex` 15, `no_dog` 10), de Wikimedia Commons (CC0 / dominio público / CC BY / CC BY-SA) con autor, URL y licencia en `metadata.csv`. Descarga: [LINK]
- **Augmentation (solo train):** flip horizontal, rotación ±15°, brillo/contraste, blur gaussiano y ruido gaussiano.
- **Limitaciones:** razas visualmente muy parecidas, sesgo de imágenes web de razas puras, sin mestizos (*closed-set*), y solo 10 imágenes por raza en `valid`/`test`.

# Modelos y entrenamiento

- **Embeddings baseline (Etapa 1):** ResNet50 ImageNet, `fc = Identity`, 2048 dim. No requiere entrenamiento y generaliza mejor fuera del dominio del dataset que los embeddings entrenados.
- **Modelo A (`resnet18_finetuned`):** ResNet18 con fine-tuning completo (LR 1e-4 backbone / 1e-3 cabeza), AdamW, weight decay 1e-4, label smoothing 0.1, cosine, batch 64, 12 épocas, early stopping (paciencia 4), mejor época 11 (val acc 0.963). Se comparó con feature extraction (val acc 0.947).
- **Modelo B (`cnn_custom`):** 5 bloques de dos Conv3×3 + BatchNorm + ReLU (32-64-128-256-256), MaxPool, GAP, Dropout 0.3 y capa de embedding de 512; 2.52 M de parámetros. AdamW lr 2e-3, weight decay 5e-4, label smoothing 0.1, cosine, 40 épocas, mejor época 38 (val acc 0.811).
- **Detector:** YOLOv8n preentrenado en COCO. `YOLO_CONF_THRESHOLD` elegido: [VALOR].
- **Umbral de similitud:** 0.875 (cosine), calibrado sobre `valid` en modo open-set dejando 10 razas fuera de la galería.
- **Elección final:** el clasificador de las Etapas 2 y 3 es el Modelo A; los embeddings de la búsqueda son los del baseline.

# Resultados

**Etapa 1 — NDCG@10 (galería `train`, Top-10):**

| Embeddings | Dim | NDCG@10 (test) | NDCG@10 (independiente) | Accuracy raza (test / indep.) |
|---|---|---|---|---|
| baseline (ResNet50) | 2048 | 0.9235 | 0.7101 | 0.963 / 0.78 |
| ResNet18 fine-tuned | 512 | 0.9519 | 0.5757 | 0.969 / 0.62 |
| CNN propia | 512 | 0.7531 | 0.2076 | 0.806 / 0.20 |

`cosine` y `l2` producen el mismo ranking (embeddings normalizados); solo cambia la escala del score.

**Etapa 2 — Clasificación:**

| Métrica | Modelo A (ResNet18 ft) | Modelo B (CNN propia) |
|---|---|---|
| Accuracy (test) | 0.9700 | 0.8157 |
| Precision / Recall / F1 (macro) | 0.9718 / 0.9700 / 0.9699 | 0.8289 / 0.8157 / 0.8134 |
| Specificity (macro) | 0.9996 | 0.9973 |
| Accuracy (independiente) | 0.56 | 0.24 |
| Parámetros / Tamaño / CPU | 11.21 M / 44.9 MB / 51.2 ms | 2.52 M / 10.1 MB / 20.9 ms |

- **Comparación de enfoques:** en `test` la búsqueda y el clasificador rinden igual (0.963 vs 0.970), pero con imágenes nuevas la búsqueda generaliza mejor (0.78 vs 0.56), admite razas nuevas sin reentrenar y permite rechazar desconocidos. El clasificador es más liviano pero *closed-set* y con probabilidades poco confiables.
- **Fine-tuning vs. CNN propia:** el fine-tuning supera a la CNN propia en 15 puntos de accuracy en `test` y 32 en el independiente; sin preentrenamiento y con ≈107 imágenes por raza, la CNN necesita 40 épocas y es muy sensible a los hiperparámetros.
- **Análisis de errores:** 21/700 errores en `test` para el Modelo A y 129/700 para el B. Pares más confundidos: Shih-Tzu→Lhasa, Malinois→German Shepherd, Bulldog→Boston Terrier, American→Irish Spaniel. En el independiente, Rhodesian Ridgeback actúa como clase sumidero y Doberman y Poodle fallan en las 4 imágenes (cambio de dominio).

# Validación end-to-end

Capturas de la app corriendo con `docker compose up`.

**Estado del backend** — `/health` con ambos checkpoints encontrados:

![health](docs/screenshots/01_health.png)

**Etapa 1 — Búsqueda por similitud** (imagen fuera de cualquier conjunto, modelo `baseline`): el Top-10 devuelve solo Pugs y la raza predicha es *Pug* (0.8511).

![Etapa 1: Top-10](docs/screenshots/02_etapa1_top10.png)
![Etapa 1: resultado](docs/screenshots/03_etapa1_resultado.png)

**Etapa 2 — Clasificación supervisada** (`resnet18_finetuned`): *Pug* con score 0.9516.

![Etapa 2: resnet18_finetuned](docs/screenshots/04_etapa2_resnet18_finetuned.png)


**Etapa 3 — Detección y clasificación:**

Un perro (Golden Retriever, det 0.9038, cls 0.3416):

![Etapa 3: un perro](docs/screenshots/05_etapa3_un_perro.png)

Varios perros (Malinois det 0.9611 / cls 0.4666 y Beagle det 0.9305 / cls 0.8165):

![Etapa 3: varios perros](docs/screenshots/06_etapa3_varios_perros.png)

Sin perros (girasoles): ninguna detección y sin error.

![Etapa 3: sin perros](docs/screenshots/07_etapa3_sin_perros.png)
![Etapa 3: sin perros, JSON](docs/screenshots/08_etapa3_sin_perros_json.png)


# Problemas encontrados y soluciones

1. **Backend sin responder (`Connection refused`).** El contenedor figuraba `Up`, pero los logs mostraron `psycopg.errors.DuplicateObject: type "embeddings" already exists` en `_ensure_schema()` de `pgvector_store.py`. Se resolvió con `docker compose restart backend`; no se perdieron datos. Posible causa: dos procesos creando la tabla a la vez (recarga automática durante otra operación).
2. **Cambio de dominio.** La accuracy del Modelo A cae de 0.970 (test) a 0.56 en el conjunto independiente. Se midió con imágenes externas y se eligió el baseline para la búsqueda por su mejor robustez.
3. **Razas parecidas y scores poco confiables.** Un Pastor Alemán se clasificó como *Malinois* con confianza 0.47 (par ya confundido en `test`), y un Golden Retriever bien clasificado tuvo score 0.34.
4. **Galería indexada.** [COMPLETAR: la base tiene 7.946 embeddings (train original) y las notebooks evalúan con 7.511 (train filtrado); indicar si se reindexó.]

# Notas importantes

- `EMBEDDING_DIM` debe coincidir con la dimensión del embedding del modelo elegido. Si cambia, la tabla `embeddings` se recrea y hay que reindexar.
- Las rutas de la galería se guardan relativas a `DATA_PATH` (por ejemplo `dataset/train/<raza>/<imagen>.jpg`), así la misma base sirve en local y en Docker.
- Los modelos (`*.pth`, `*.pt`, `*.onnx`) y los datos no se versionan (ver `.gitignore`).
- Los pesos preentrenados (torchvision y YOLO) se descargan en el primer uso: se necesita conexión a internet.

# Entrega

- Pull Request desde `feature/tp2-razas-perros` hacia `main` de este repositorio, **sin mergear**.
- Notebooks `1-pre-processing.ipynb` y `2-train.ipynb` ejecutadas, con sus salidas.
- El sistema funciona con:

```bash
docker compose build
docker compose up
```
