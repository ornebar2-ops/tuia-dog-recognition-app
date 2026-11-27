"""Carga de los splits definidos en 1-pre-processing.ipynb y Dataset de PyTorch.

Convencion: los splits se guardan en `<DATA_PATH>/splits/` (junto a `dataset/`):
  - splits.csv        columnas: split (train|valid|test), raza, ruta_rel (relativa a DATA_PATH)
  - class_names.json  lista ordenada de razas: define el mapeo indice -> raza
Si no existen, se escanean las carpetas train/ valid/ test/ del dataset (sin filtrado).
"""
from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Optional, Sequence

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, get_worker_info

from lib.preprocessing import bgr_to_rgb, preprocess_rgb_image

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_breed(name: str) -> str:
    """Colapsa espacios multiples ('American  Spaniel' -> 'American Spaniel')."""
    return re.sub(r"\s+", " ", str(name)).strip()


def splits_dir(dataset_path: Path) -> Path:
    return Path(dataset_path).parent / "splits"


def load_splits(dataset_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Devuelve (df con columnas split/raza/ruta_rel, lista ordenada de clases).

    `ruta_rel` es relativa a `dataset_path.parent` (DATA_PATH).
    """
    dataset_path = Path(dataset_path)
    csv_path = splits_dir(dataset_path) / "splits.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)[["split", "raza", "ruta_rel"]]
        logger.info("Splits cargados de %s (%d imagenes)", csv_path, len(df))
    else:
        logger.warning("No existe %s: se escanea %s sin filtrado de calidad", csv_path, dataset_path)
        rows = []
        for split in ("train", "valid", "test"):
            for breed_dir in sorted(p for p in (dataset_path / split).iterdir() if p.is_dir()):
                for f in sorted(breed_dir.iterdir()):
                    if f.suffix.lower() in IMAGE_SUFFIXES:
                        rows.append(
                            {
                                "split": split,
                                "raza": breed_dir.name,
                                "ruta_rel": f.relative_to(dataset_path.parent).as_posix(),
                            }
                        )
        df = pd.DataFrame(rows)

    df["raza"] = df["raza"].map(normalize_breed)
    classes_path = splits_dir(dataset_path) / "class_names.json"
    if classes_path.exists():
        classes = [normalize_breed(c) for c in json.loads(classes_path.read_text(encoding="utf-8"))]
    else:
        classes = sorted(df["raza"].unique().tolist())
    missing = set(df["raza"].unique()) - set(classes)
    if missing:
        raise ValueError(f"Razas en splits.csv que no estan en class_names.json: {sorted(missing)}")
    return df.reset_index(drop=True), classes


class DogBreedDataset(Dataset):
    """Dataset de razas. `df` necesita las columnas `ruta_rel` (o ruta absoluta) y `raza`.

    Aplica el preprocesamiento compartido (lib.preprocessing). `transform` es la augmentation
    (solo para train); para valid / test / independiente se deja en None.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        root: Path,
        class_to_idx: dict[str, int],
        image_size: int = 224,
        transform: Optional[A.Compose] = None,
    ) -> None:
        self.paths = [Path(root) / p for p in df["ruta_rel"]]  # una ruta absoluta pisa a root
        self.labels = [class_to_idx[normalize_breed(b)] for b in df["raza"]]
        self.image_size = image_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        image = cv2.imread(str(self.paths[idx]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"No se pudo leer la imagen: {self.paths[idx]}")
        tensor = preprocess_rgb_image(bgr_to_rgb(image), self.image_size, self.transform)
        return tensor, self.labels[idx]


def seed_worker(worker_id: int) -> None:
    """worker_init_fn: cada worker del DataLoader necesita su propia semilla de augmentation.

    Sin esto, los workers (fork) heredan el mismo estado aleatorio de Albumentations y generan
    las mismas augmentations.
    """
    info = get_worker_info()
    seed = (torch.initial_seed() + worker_id) % 2**32
    random.seed(seed)
    np.random.seed(seed)
    transform = getattr(info.dataset, "transform", None) if info else None
    if transform is not None and hasattr(transform, "set_random_seed"):
        transform.set_random_seed(seed)


def class_to_idx_from(classes: Sequence[str]) -> dict[str, int]:
    return {c: i for i, c in enumerate(classes)}
