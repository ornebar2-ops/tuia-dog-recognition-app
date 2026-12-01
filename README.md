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
| Modelo A — ResNet18 fine-tuned | `models/resnet18_finetuned.pth` | [resnet18_finetuned.pth](https://drive.google.com/file/d/1Prljz_cTWj-EHsLn-b__uKQoKqw6sbl2/view?usp=sharing) |
| Modelo B — CNN propia | `models/cnn_custom.pth` | [cnn_custom.pth](https://drive.google.com/file/d/1RKIVTsbfe5rrIrOtZmU2PnC3MaumgTWL/view?usp=sharing) |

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

El script indexa solo las **7.511 imágenes de `train` que quedaron después del filtrado** (lee `data/splits/splits.csv`, que está versionado). Con `--all-files` indexa la carpeta completa, como el script original. La base entregada está indexada con el modelo `baseline` (2048 dimensiones).

> Si ya tenían una base indexada de antes, bórrenla antes de reindexar para no duplicar registros: `docker compose down -v` (borra el volumen de PostgreSQL) y `docker compose up -d`.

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
python scripts/compare_yolo_conf.py --root data/independent                # compara umbrales de YOLO (Etapa 3)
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
| `YOLO_CONF_THRESHOLD` | `0.25` | Confianza mínima del detector (ver [comparación](#etapa-3--umbral-de-yolo)) |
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
- **Conjunto independiente:** 125 imágenes fuera del dataset (`clean` 100 en 25 razas × 4, `complex` 15, `no_dog` 10), de Wikimedia Commons (CC0 / dominio público / CC BY / CC BY-SA) con autor, URL y licencia en `metadata.csv`. Cada imagen se revisó visualmente (un solo perro de la raza en `clean`, foto real, sin personas identificables) y una validación automática verifica cantidades, metadata y que ninguna sea casi-duplicado del dataset de Kaggle (dHash). Descarga (solo lectura): [conjunto independiente](https://drive.google.com/drive/folders/126ii64goZnwqkzxwNySwfCJ7YzgKGeuA?usp=sharing)
- **Augmentation (solo train):** flip horizontal, rotación ±15°, brillo/contraste, blur gaussiano y ruido gaussiano.
- **Limitaciones:** razas visualmente muy parecidas, sesgo de imágenes web de razas puras, sin mestizos (*closed-set*), y solo 10 imágenes por raza en `valid`/`test`.

# Modelos y entrenamiento

- **Embeddings baseline (Etapa 1):** ResNet50 ImageNet, `fc = Identity`, 2048 dim. No requiere entrenamiento y generaliza mejor fuera del dominio del dataset que los embeddings entrenados.
- **Modelo A (`resnet18_finetuned`):** ResNet18 con fine-tuning completo (LR 1e-4 backbone / 1e-3 cabeza), AdamW, weight decay 1e-4, label smoothing 0.1, cosine, batch 64, 12 épocas, early stopping (paciencia 4), mejor época 11 (val acc 0.963). Se comparó con feature extraction (val acc 0.947).
- **Modelo B (`cnn_custom`):** 5 bloques de dos Conv3×3 + BatchNorm + ReLU (32-64-128-256-256), MaxPool, GAP, Dropout 0.3 y capa de embedding de 512; 2.52 M de parámetros. AdamW lr 2e-3, weight decay 5e-4, label smoothing 0.1, cosine, 40 épocas, mejor época 38 (val acc 0.811).
- **Detector:** YOLOv8n preentrenado en COCO, clase 16 (`dog`). `YOLO_CONF_THRESHOLD` elegido: **0.25** (ver comparación en Resultados).
- **Umbral de similitud:** 0.875 (cosine; 0.669 con l2), calibrado sobre `valid` en modo open-set dejando 10 razas fuera de la galería.
- **Entrenamiento:** los modelos se entrenaron una vez en Colab (T4) con `2-train.ipynb`; los checkpoints y los historiales de entrenamiento quedaron en Drive y la notebook los carga con `ENTRENAR = False` para no repetir el entrenamiento.
- **Elección final:** el clasificador de las Etapas 2 y 3 es el Modelo A; los embeddings de la búsqueda son los del baseline.

# Resultados

**Etapa 1 — NDCG@10 (galería `train`, Top-10):**

| Embeddings | Dim | NDCG@10 (test) | NDCG@10 (independiente) | Accuracy raza (test / indep.) |
|---|---|---|---|---|
| baseline (ResNet50) | 2048 | 0.9235 | 0.8381 | 0.963 / 0.92 |
| ResNet18 fine-tuned | 512 | 0.9519 | 0.7332 | 0.969 / 0.77 |
| CNN propia | 512 | 0.7531 | 0.3250 | 0.806 / 0.35 |

`cosine` y `l2` producen el mismo ranking (embeddings normalizados); solo cambia la escala del score.

**Etapa 1 con el umbral de la app (0.875):**

| Consultas | Accuracy sin umbral | Accuracy con umbral (`unknown` = error) | % rechazadas | Accuracy sobre aceptadas |
|---|---|---|---|---|
| `test` | 0.963 | 0.940 | 2.3 % | 0.962 |
| Independiente (`clean`) | 0.920 | 0.650 | 34 % | 0.985 |
| Independiente (`no_dog`) | — | — | 9 de 10 rechazadas | — |

Con fotos de otra fuente el umbral (calibrado sobre `valid`, del mismo dataset) rechaza un tercio de las consultas, pero cuando responde acierta el 98,5 %.

**Casi-duplicados no detectados por dHash:** con embeddings (coseno > 0.95) aparecen 122 imágenes de `test` (17 %) con una casi-copia en `train`. Sin ellas, la búsqueda pasa de 0.963 a 0.960 y el Modelo A de 0.970 a 0.964: el efecto es menor a un punto.

**Etapa 2 — Clasificación:**

| Métrica | Modelo A (ResNet18 ft) | Modelo B (CNN propia) |
|---|---|---|
| Accuracy (test) | 0.9700 | 0.8157 |
| Precision / Recall / F1 (macro) | 0.9718 / 0.9700 / 0.9699 | 0.8289 / 0.8157 / 0.8134 |
| Specificity (macro) | 0.9996 | 0.9973 |
| Accuracy / F1 (independiente) | 0.72 / 0.755 | 0.37 / 0.430 |
| Parámetros / Tamaño / CPU | 11.21 M / 44.9 MB / 69.2 ms | 2.52 M / 10.1 MB / 24.5 ms |

- **Comparación de enfoques:** en `test` la búsqueda y el clasificador rinden igual (0.963 vs 0.970), pero con imágenes nuevas la búsqueda generaliza mejor (0.92 vs 0.72), admite razas nuevas sin reentrenar y permite rechazar desconocidos. El clasificador es más liviano pero *closed-set* y con probabilidades poco confiables.
- **Fine-tuning vs. CNN propia:** el fine-tuning supera a la CNN propia en 15 puntos de accuracy en `test` y 35 en el independiente; sin preentrenamiento y con ≈107 imágenes por raza, la CNN necesita 40 épocas y es muy sensible a los hiperparámetros.
- **Análisis de errores:** 21/700 errores en `test` para el Modelo A y 129/700 para el B. Pares más confundidos: Shih-Tzu→Lhasa, Malinois→German Shepherd, Bulldog→Boston Terrier, American→Irish Spaniel. En el independiente, Rhodesian Ridgeback actúa como clase sumidero (recibe errores de Boxer, Golden y Doberman) y las razas más difíciles son Boxer, Doberman, Poodle y Malinois (1 de 4) por cambio de dominio.

### Etapa 3 — umbral de YOLO

`python scripts/compare_yolo_conf.py --root data/independent` sobre las 15 escenas `complex` (cantidad real de perros en `metadata.csv`) y las 10 imágenes `no_dog`:

| Umbral | Escenas con la cantidad exacta | Perros no detectados (de 36) | Detecciones de más | Imágenes sin perros con alguna detección |
|---|---|---|---|---|
| 0.15 | 4 / 15 | 16 | 3 | 2 / 10 |
| **0.25** | **4 / 15** | **16** | **3** | **2 / 10** |
| 0.40 | 5 / 15 | 18 | 2 | 2 / 10 |

**Elegido: 0.25.** 0.15 y 0.25 dan exactamente lo mismo: bajar el umbral no recupera ningún perro, porque los que faltan YOLO directamente no los propone (perros superpuestos, muy chicos o tapados, como en la camada de 7 cachorros, donde detecta 3). Subir a 0.40 corrige una detección de más pero pierde 2 perros más (en la escena de trineo con 3 perros pasa de 1 a 0). Para la app es peor perder un perro que tener una caja de más, porque un perro no detectado ni siquiera se clasifica; por eso elegimos 0.25, que además es el valor por defecto de YOLO. Las 2 imágenes sin perros con detección son un zorro y un lobo (cánidos), que ningún umbral de los probados filtra (aparecen incluso con 0.40); como el clasificador no rechaza, a esos animales les asignaría una raza. En escenas complejas YOLO detecta 20 de 36 perros: es la principal limitación de la Etapa 3.

# Validación end-to-end

Capturas de la app corriendo con `docker compose up`.

**Estado del backend** — `/health` con ambos checkpoints encontrados:

![health](docs/screenshots/01_health.png)

**Etapa 1 — Búsqueda por similitud** (imagen fuera de cualquier conjunto, modelo `baseline`): el Top-10 devuelve solo Pugs y la raza predicha es *Pug* (0.8511).

![Etapa 1: Top-10](docs/screenshots/02_etapa1_top10.png)
![Etapa 1: resultado](docs/screenshots/03_etapa1_resultado.png)

**Etapa 2 — Clasificación supervisada** (`resnet18_finetuned`): *Pug* con score 0.9516.

![Etapa 2: resnet18_finetuned](docs/screenshots/04_etapa2_resnet18_finetuned.png)

Comparación de los dos modelos en la pestaña de la Etapa 2 (fotos fuera del dataset):

| Imagen | Modelo A (`resnet18_finetuned`) | Modelo B (`cnn_custom`) |
|---|---|---|
| Golden Retriever de estudio | Golden Retriever, 0.6125 | Golden Retriever, 0.3240 |
| Gato | Malinois, 0.2733 | Greyhound, 0.8982 |

Los dos aciertan el Golden, pero el Modelo B asigna 0.90 a una raza para un gato: sus probabilidades no sirven para saber cuándo se equivoca. En el Modelo A los casos dudosos quedan con probabilidad baja. En la Etapa 3, el mismo gato da 0 detecciones (YOLO filtra antes de clasificar), y una foto con tres perros da tres cajas: Labrador (0.69), French Bulldog (0.78) y un caniche clasificado como Cockapoo (0.21, cruza de caniche).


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
2. **Cambio de dominio.** La accuracy del Modelo A cae de 0.970 (test) a 0.72 en el conjunto independiente (B: de 0.816 a 0.37). Se midió con imágenes externas y se eligió el baseline para la búsqueda por su mejor robustez.
3. **Razas parecidas y scores poco confiables.** Un Pastor Alemán se clasificó como *Malinois* con confianza 0.47 (par ya confundido en `test`), y un Golden Retriever bien clasificado tuvo score 0.34.
4. **Galería indexada.** `build_index.py` indexaba la carpeta `train` completa (7.946 imágenes, incluidas las borrosas y las casi-duplicadas de `valid`/`test`), mientras que las notebooks evalúan con el `train` filtrado (7.511). Se modificó el script para que lea `data/splits/splits.csv` y la base se reindexó con las 7.511.
5. **Conjunto independiente.** En una primera versión la selección quedó con los primeros resultados de cada búsqueda, sin revisar, e incluía imágenes inválidas (esqueletos, varias razas o varios perros, una pintura). Se revisó cada imagen, se repitió la búsqueda de Siberian Husky (traía trineos), se reemplazaron dos imágenes que la validación detectó como casi-duplicados de Kaggle y se volvieron a evaluar los mismos modelos.
6. **Probabilidades del clasificador.** En la app, un gato clasificado con el Modelo B dio *Greyhound* con 0.90, y con el Modelo A *Malinois* con 0.27. El clasificador es *closed-set*: el filtro de "no es perro" lo da YOLO en la Etapa 3 (el mismo gato da 0 detecciones).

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
