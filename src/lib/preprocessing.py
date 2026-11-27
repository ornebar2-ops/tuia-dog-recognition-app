"""Preprocesamiento compartido entre las notebooks y los servicios de la app.

Es la UNICA fuente de verdad del pipeline: BGR (OpenCV) -> RGB -> letterbox a IMAGE_SIZE ->
escala [0, 1] -> normalizacion ImageNet -> tensor CHW. Si cambia algo aca, cambia en el
entrenamiento y en la inferencia a la vez (causa numero uno de "anda en la notebook pero no
en la app").
"""
from __future__ import annotations

from typing import Optional

import albumentations as A
import cv2
import numpy as np
import torch

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
PAD_COLOR: tuple[int, int, int] = (114, 114, 114)


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convierte una imagen de BGR a RGB manejando escala de grises y canal alfa."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("La imagen de entrada esta vacia o es None.")
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    if image_bgr.shape[2] == 4:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def letterbox_resize(
    image_rgb: np.ndarray,
    image_size: int = 224,
    pad_color: tuple[int, int, int] = PAD_COLOR,
) -> np.ndarray:
    """Redimensiona a image_size x image_size preservando la relacion de aspecto (padding)."""
    h, w = image_rgb.shape[:2]
    if h == image_size and w == image_size:
        return image_rgb
    scale = image_size / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)
    pad_w, pad_h = image_size - new_w, image_size - new_h
    left, top = pad_w // 2, pad_h // 2
    return cv2.copyMakeBorder(
        resized, top, pad_h - top, left, pad_w - left,
        borderType=cv2.BORDER_CONSTANT, value=pad_color,
    )


def rgb_to_tensor(
    image_rgb: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Normaliza (ImageNet) y convierte una matriz RGB uint8 HWC a un tensor float32 CHW."""
    arr = image_rgb.astype(np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)) / np.asarray(
        std, dtype=np.float32
    ).reshape(1, 1, 3)
    return torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (2, 0, 1))))


def preprocess_rgb_image(
    image_rgb: np.ndarray,
    image_size: int = 224,
    transform: Optional[A.Compose] = None,
) -> torch.Tensor:
    """RGB uint8 -> tensor CHW. Si se pasa `transform` (augmentation) se aplica ANTES del letterbox.

    Se usa en el entrenamiento (Dataset); para train se pasa `get_train_augmentation()` y para
    valid / test / independiente `transform=None`.
    """
    if transform is not None:
        image_rgb = transform(image=image_rgb)["image"]
    return rgb_to_tensor(letterbox_resize(image_rgb, image_size=image_size))


def preprocess_bgr_image(
    image_bgr: np.ndarray, image_size: int = 224, add_batch_dim: bool = True
) -> torch.Tensor:
    """Pipeline de inferencia: BGR crudo (como lo entrega la app) -> tensor listo para el modelo."""
    tensor = preprocess_rgb_image(bgr_to_rgb(image_bgr), image_size=image_size)
    return tensor.unsqueeze(0) if add_batch_dim else tensor


def get_train_augmentation() -> A.Compose:
    """Data augmentation (Albumentations 2.x). Aplicar SOLO sobre train, sobre RGB uint8.

    Nota: en Albumentations 2.x el relleno de Affine se llama `fill` (el viejo `cval` se ignora
    y rellenaria con negro). Se usa el mismo gris que el letterbox para que el relleno por
    rotacion se parezca al padding que ve el clasificador con los recortes de YOLO.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(rotate=(-15, 15), fill=PAD_COLOR[0], p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
    ])
