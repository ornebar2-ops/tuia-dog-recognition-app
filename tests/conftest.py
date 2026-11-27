"""Fixtures compartidas. Los tests no necesitan internet, GPU ni el dataset real:
usan un dataset sintetico (razas = patrones de color distintos) y evitan descargar pesos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

BREEDS = ["Alpha Hound", "Beta  Terrier", "Gamma Collie", "Delta Pug"]  # doble espacio a proposito
SPLIT_SIZES = {"train": 12, "valid": 4, "test": 4}


def _fake_image(breed_idx: int, rng: np.random.Generator, size: int = 224) -> np.ndarray:
    """Imagen BGR: color base propio de la raza + ruido (separable, para que aprenda rapido)."""
    base = np.zeros((size, size, 3), np.float32)
    base[..., breed_idx % 3] = 200
    base[: size // 2, :, (breed_idx + 1) % 3] = 40 * (breed_idx + 1)
    noise = rng.normal(0, 25, base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory) -> Path:
    """data/ con dataset/{train,valid,test}/<raza>/*.jpg y splits/{splits.csv,class_names.json}."""
    data = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rows = []
    for split, n in SPLIT_SIZES.items():
        for b, breed in enumerate(BREEDS):
            folder = data / "dataset" / split / breed
            folder.mkdir(parents=True)
            for i in range(n):
                path = folder / f"{i:02d}.jpg"
                cv2.imwrite(str(path), _fake_image(b, rng))
                rows.append({"split": split, "raza": " ".join(breed.split()), "ruta_rel": path.relative_to(data).as_posix()})
    (data / "splits").mkdir()
    pd.DataFrame(rows).to_csv(data / "splits" / "splits.csv", index=False)
    classes = sorted({r["raza"] for r in rows})
    (data / "splits" / "class_names.json").write_text(json.dumps(classes), encoding="utf-8")
    return data


@pytest.fixture()
def no_pretrained_download(monkeypatch):
    """Evita descargar pesos de ImageNet: los constructores de torchvision ignoran `weights`."""
    import torchvision.models as models

    for name in ("resnet18", "resnet50"):
        original = getattr(models, name)
        monkeypatch.setattr(models, name, lambda weights=None, _o=original, **kw: _o(weights=None, **kw))
