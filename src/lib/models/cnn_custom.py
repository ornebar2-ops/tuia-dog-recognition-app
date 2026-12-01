"""CNN propia (Modelo B) entrenada desde cero para clasificar razas de perros.

Vive en un modulo (y no en la notebook) para que `torch.load(path, weights_only=False)` pueda
reconstruir la clase desde el backend: el pickle guarda la ruta `lib.models.cnn_custom.CNNCustom`.

Arquitectura (entrada 3x224x224):

    Bloque 1: Conv(3->32, stride 2) + Conv(32->32)    -> MaxPool   112 -> 56
    Bloque 2: Conv(32->64)  + Conv(64->64)            -> MaxPool    56 -> 28
    Bloque 3: Conv(64->128) + Conv(128->128)          -> MaxPool    28 -> 14
    Bloque 4: Conv(128->256) + Conv(256->256)         -> MaxPool    14 -> 7
    Bloque 5: Conv(256->256) + Conv(256->256)                        7 -> 7
    Global Average Pooling -> Dropout -> Linear(256 -> embedding_dim) + BN + ReLU   (EMBEDDING)
    Dropout -> Linear(embedding_dim -> num_clases)                                  (CLASIFICADOR)

Cada Conv es Conv3x3 + BatchNorm + ReLU. La capa de embedding (dimension EMBEDDING_DIM) queda
justo antes del clasificador, asi se puede usar en la busqueda por similitud (Etapa 1).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_bn_relu(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class CNNCustom(nn.Module):
    """CNN de 5 bloques convolucionales con global pooling y una capa de embedding."""

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 512,
        channels: tuple[int, ...] = (32, 64, 128, 256, 256),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        # Lista de razas (indice -> nombre). La completa `train_classifier` antes de guardar,
        # para que la app no dependa de que el dataset este presente.
        self.classes: list[str] = []

        blocks: list[nn.Module] = []
        in_ch = 3
        for i, out_ch in enumerate(channels):
            # El primer conv del primer bloque usa stride 2 (stem): reduce el costo de computo
            # a la mitad de resolucion sin perder demasiado detalle del pelaje.
            first_stride = 2 if i == 0 else 1
            layers: list[nn.Module] = [
                _conv_bn_relu(in_ch, out_ch, stride=first_stride),
                _conv_bn_relu(out_ch, out_ch),
            ]
            if i < len(channels) - 1:  # el ultimo bloque no hace pooling (7x7 -> GAP)
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            blocks.append(nn.Sequential(*layers))
            in_ch = out_ch
        self.backbone = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.embedding = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_ch, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Vector de embedding (batch, embedding_dim): salida de la capa previa al clasificador."""
        x = self.pool(self.backbone(x)).flatten(1)
        return self.embedding(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))
