from __future__ import annotations

import copy
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import onnxruntime
from torch.utils.data import DataLoader

from lib.data import (
    DogBreedDataset,
    class_to_idx_from,
    load_splits,
    seed_worker,
)
from lib.evaluation.classification import classification_metrics
from lib.models.cnn_custom import CNNCustom
from lib.preprocessing import get_train_augmentation, preprocess_bgr_image

logger = logging.getLogger(__name__)

# Hiperparametros por defecto de cada modelo. Se pueden pisar desde la notebook con
# `classifier.set_hparams(epochs=5, ...)` sin tocar el codigo (no hay valores hardcodeados en
# el loop de entrenamiento). `save_path` permite guardar un experimento en otro checkpoint.
DEFAULT_HPARAMS: dict[str, dict[str, Any]] = {
    # Modelo A: ResNet18 preentrenada en ImageNet. strategy: finetune | feature_extraction.
    "resnet18_finetuned": {
        "strategy": "finetune",
        "pretrained": True,
        "epochs": 12,
        "batch_size": 64,
        "lr_backbone": 1e-4,  # LR bajo para no destruir los pesos preentrenados (clase 2b)
        "lr_head": 1e-3,
        "weight_decay": 1e-4,
        "label_smoothing": 0.1,
        "patience": 4,
        "use_class_weights": False,
        "num_workers": 2,
        "seed": 42,
        "save_path": None,
    },
    # Modelo B: CNN propia desde cero (necesita mas epocas y mas regularizacion).
    "cnn_custom": {
        "embedding_dim": 512,
        "dropout": 0.3,
        "epochs": 40,
        "batch_size": 64,
        "lr": 2e-3,
        "weight_decay": 5e-4,
        "label_smoothing": 0.1,
        "patience": 8,
        "use_class_weights": False,
        "num_workers": 2,
        "seed": 42,
        "save_path": None,
    },
}


class ClassifierService:
    """Etapa 2: entrenamiento y comparacion de modelos de clasificacion.

    Funciones a implementar por el estudiante:
      - train_classifier()
      - evaluate_classifier()
      - extract_custom_embedding(image)

    La carga de checkpoints (.pth / .onnx) y la seleccion del modelo activo
    ya estan provistas.
    """

    def __init__(
        self,
        checkpoints: dict[str, Path],
        image_size: int,
        dataset_path: Path,
        output_path: Path,
        active_model: str = "resnet18_finetuned",
    ) -> None:
        # checkpoints: nombre logico -> ruta del archivo (ej. resnet18_finetuned -> models/resnet18_finetuned.pth)
        self.checkpoints = checkpoints
        self.image_size = image_size
        self.dataset_path = dataset_path
        self.output_path = output_path
        self.active_model_name = active_model
        self._loaded: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Infraestructura provista
    # ------------------------------------------------------------------

    def set_active_model(self, name: str) -> None:
        """Define que checkpoint usan extract_custom_embedding y la clasificacion.

        Valores esperados: resnet18_finetuned | cnn_custom.
        """
        if name not in self.checkpoints:
            raise ValueError(f"Unknown model '{name}'. Expected one of: {sorted(self.checkpoints)}")
        self.active_model_name = name

    @property
    def active_checkpoint(self) -> Path:
        return self.checkpoints[self.active_model_name]

    def load_model(self, name: str | None = None) -> Any:
        """Carga (con cache) el checkpoint del modelo indicado o del activo.

        Soporta modelos PyTorch (.pth) y exportados a ONNX (.onnx).
        """
        key = name or self.active_model_name
        if key in self._loaded:
            return self._loaded[key]
        path = self.checkpoints[key]
        if not path.exists():
            raise ValueError(
                f"Checkpoint not found: {path}. Entrena el modelo (Etapa 2) y guardalo en esa ruta."
            )
        suf = path.suffix.lower()
        if suf == ".pth":
            model = torch.load(path, map_location="cpu", weights_only=False)
        elif suf == ".onnx":
            model = onnxruntime.InferenceSession(str(path))
        else:
            raise ValueError(f"Unsupported model format (expected .pth or .onnx): {path}")
        self._loaded[key] = model
        return model

    # ------------------------------------------------------------------
    # Hiperparametros e infraestructura de entrenamiento (helpers privados)
    # ------------------------------------------------------------------

    _hparam_overrides: dict[str, dict[str, Any]] | None = None
    _device: torch.device | None = None

    def set_hparams(self, **overrides: Any) -> None:
        """Pisa hiperparametros del modelo activo (ej: set_hparams(epochs=5, lr_head=3e-3))."""
        unknown = set(overrides) - set(DEFAULT_HPARAMS[self.active_model_name])
        if unknown:
            raise ValueError(f"Hiperparametros desconocidos para {self.active_model_name}: {sorted(unknown)}")
        if self._hparam_overrides is None:
            self._hparam_overrides = {}
        self._hparam_overrides.setdefault(self.active_model_name, {}).update(overrides)

    @property
    def hparams(self) -> dict[str, Any]:
        """Hiperparametros efectivos del modelo activo (defaults + overrides)."""
        hp = dict(DEFAULT_HPARAMS[self.active_model_name])
        hp.update((self._hparam_overrides or {}).get(self.active_model_name, {}))
        return hp

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return self._device

    def history_path(self, checkpoint: Path | None = None) -> Path:
        """JSON con el historial por epoca (loss / accuracy de train y valid) del entrenamiento."""
        ckpt = Path(checkpoint) if checkpoint else self.active_checkpoint
        return self.output_path / f"{ckpt.stem}_history.json"

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _build_model(self, num_classes: int, hp: dict[str, Any]) -> nn.Module:
        name = self.active_model_name
        if name == "resnet18_finetuned":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if hp["pretrained"] else None
            model = models.resnet18(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)  # una salida por raza
            if hp["strategy"] == "feature_extraction":
                for pname, param in model.named_parameters():
                    param.requires_grad = pname.startswith("fc.")
            elif hp["strategy"] != "finetune":
                raise ValueError(f"strategy invalida: {hp['strategy']} (finetune | feature_extraction)")
            return model
        if name == "cnn_custom":
            return CNNCustom(num_classes, embedding_dim=hp["embedding_dim"], dropout=hp["dropout"])
        raise ValueError(f"Modelo desconocido: {name}")

    def _build_optimizer(self, model: nn.Module, hp: dict[str, Any]) -> torch.optim.Optimizer:
        if self.active_model_name == "resnet18_finetuned":
            head = list(model.fc.parameters())
            head_ids = {id(p) for p in head}
            backbone = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
            groups: list[dict[str, Any]] = [{"params": head, "lr": hp["lr_head"]}]
            if backbone:  # feature extraction: backbone congelado, solo se entrena la cabeza
                groups.append({"params": backbone, "lr": hp["lr_backbone"]})
            return torch.optim.AdamW(groups, weight_decay=hp["weight_decay"])
        return torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

    def _run_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scaler: torch.amp.GradScaler,
        train: bool,
        freeze_backbone: bool = False,
    ) -> tuple[float, float]:
        """Una epoca de entrenamiento o validacion. Devuelve (loss, accuracy) promedio."""
        if train:
            model.train()
            if freeze_backbone:
                # Con el backbone congelado tambien hay que dejar sus BatchNorm en eval: si no,
                # sus estadisticas siguen actualizandose aunque los pesos no cambien.
                for child_name, child in model.named_children():
                    if child_name != "fc":
                        child.eval()
        else:
            model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for imgs, labels in loader:
                imgs = imgs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                with torch.autocast(device_type=self.device.type, enabled=scaler.is_enabled()):
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                total_loss += loss.item() * labels.size(0)
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)
        return total_loss / total, correct / total

    # ------------------------------------------------------------------
    # Etapa 2: funciones a implementar
    # ------------------------------------------------------------------

    def train_classifier(self) -> None:
        """
        Entrena el clasificador de razas del modelo activo sobre los splits de la Parte 1
        (`<DATA_PATH>/splits/splits.csv`: train para entrenar, valid para elegir el mejor epoch).

        - Preprocesamiento compartido (lib.preprocessing) y augmentation solo sobre train.
        - Modelo A (resnet18_finetuned): ResNet18 de ImageNet, fc nueva, LR diferenciado
          backbone / cabeza (o solo cabeza con strategy="feature_extraction").
        - Modelo B (cnn_custom): lib.models.cnn_custom.CNNCustom desde cero.
        - Early stopping por accuracy de validacion; se guarda el MEJOR epoch como modelo
          completo (torch.save(model)) con la lista de razas en `model.classes`.
        - Historial por epoca en `OUTPUT_PATH/<checkpoint>_history.json`.
        """
        name = self.active_model_name
        hp = self.hparams
        self._seed_everything(hp["seed"])

        df, classes = load_splits(self.dataset_path)
        class_to_idx = class_to_idx_from(classes)
        root = self.dataset_path.parent
        train_df, val_df = df[df["split"] == "train"], df[df["split"] == "valid"]
        if train_df.empty or val_df.empty:
            raise ValueError("Los splits no tienen imagenes de train y/o valid.")

        train_ds = DogBreedDataset(
            train_df, root, class_to_idx, self.image_size, transform=get_train_augmentation()
        )
        val_ds = DogBreedDataset(val_df, root, class_to_idx, self.image_size)
        generator = torch.Generator().manual_seed(hp["seed"])
        use_cuda = self.device.type == "cuda"
        nw = int(hp["num_workers"])
        train_loader = DataLoader(
            train_ds, batch_size=hp["batch_size"], shuffle=True, num_workers=nw,
            pin_memory=use_cuda, worker_init_fn=seed_worker, generator=generator,
            drop_last=len(train_ds) > hp["batch_size"],  # BatchNorm1d no admite batches de 1
            persistent_workers=nw > 0,
        )
        val_loader = DataLoader(
            val_ds, batch_size=hp["batch_size"], shuffle=False, num_workers=nw,
            pin_memory=use_cuda, persistent_workers=nw > 0,
        )

        model = self._build_model(len(classes), hp).to(self.device)
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(
            "%s | %d clases | %d train / %d valid | params: %.2fM totales, %.2fM entrenables | %s",
            name, len(classes), len(train_ds), len(val_ds), total_p / 1e6, train_p / 1e6, self.device,
        )

        weight = None
        if hp["use_class_weights"]:
            counts = np.bincount(train_ds.labels, minlength=len(classes)).astype(np.float32)
            weight = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)))
            weight = weight.to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=hp["label_smoothing"])
        optimizer = self._build_optimizer(model, hp)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["epochs"])
        scaler = torch.amp.GradScaler(self.device.type, enabled=use_cuda)
        freeze_backbone = name == "resnet18_finetuned" and hp["strategy"] == "feature_extraction"

        history: dict[str, list[float]] = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [],
        }
        best = {"acc": -1.0, "loss": float("inf"), "epoch": 0, "state": None}
        epochs_without_improvement = 0
        t_start = time.time()
        for epoch in range(1, hp["epochs"] + 1):
            t0 = time.time()
            tr_loss, tr_acc = self._run_epoch(
                model, train_loader, criterion, optimizer, scaler, True, freeze_backbone
            )
            va_loss, va_acc = self._run_epoch(model, val_loader, criterion, None, scaler, False)
            history["lr"].append(optimizer.param_groups[0]["lr"])
            scheduler.step()
            for key, value in zip(
                ("train_loss", "train_acc", "val_loss", "val_acc"), (tr_loss, tr_acc, va_loss, va_acc)
            ):
                history[key].append(value)
            logger.info(
                "Epoca %d/%d - train loss %.4f acc %.3f | val loss %.4f acc %.3f | %.0fs",
                epoch, hp["epochs"], tr_loss, tr_acc, va_loss, va_acc, time.time() - t0,
            )

            if va_acc > best["acc"] or (va_acc == best["acc"] and va_loss < best["loss"]):
                best.update(
                    acc=va_acc, loss=va_loss, epoch=epoch,
                    state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                )
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= hp["patience"]:
                    logger.info("Early stopping en la epoca %d (mejor: epoca %d)", epoch, best["epoch"])
                    break

        # Se guarda el mejor epoch segun validacion, no el ultimo.
        model.load_state_dict(best["state"])
        model.classes = list(classes)  # indice -> raza, viaja con el modelo
        model.meta = {
            "name": name, "image_size": self.image_size, "best_epoch": best["epoch"],
            "best_val_acc": best["acc"], "hparams": {k: str(v) if isinstance(v, Path) else v for k, v in hp.items()},
        }
        model.cpu().eval()

        save_path = Path(hp["save_path"]) if hp["save_path"] else self.active_checkpoint
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, save_path)  # modelo completo: load_model usa weights_only=False
        self._loaded.pop(name, None)  # que el proximo load_model lea el checkpoint nuevo
        self.output_path.mkdir(parents=True, exist_ok=True)
        history_file = self.history_path(save_path)
        history_file.write_text(
            json.dumps(
                {
                    "model": name, "checkpoint": str(save_path), "best_epoch": best["epoch"],
                    "best_val_acc": best["acc"], "train_time_s": round(time.time() - t_start, 1),
                    "hparams": model.meta["hparams"], "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(
            "Checkpoint guardado en %s (mejor epoca %d, val acc %.3f). Historial: %s",
            save_path, best["epoch"], best["acc"], history_file,
        )

    def evaluate_classifier(self) -> dict[str, float]:
        """
        Evalua el modelo activo sobre el conjunto de test de los splits de la Parte 1.

        Retorna {"accuracy", "precision", "recall", "specificity", "f1"}: precision, recall, f1 y
        especificidad son macro (promedio por raza; especificidad one-vs-rest).
        """
        return self.evaluate_split("test")

    def extract_custom_embedding(self, image: np.ndarray) -> list[float]:
        """
        Embedding de una imagen BGR con el modelo propio activo: salida de la capa previa al
        clasificador (512-d del avgpool en ResNet18; capa `embedding` de la CNN propia),
        normalizado L2. Usa el mismo preprocesamiento que el entrenamiento.
        """
        model = self.load_model()
        if not isinstance(model, nn.Module):
            raise ValueError(
                "extract_custom_embedding requiere un checkpoint .pth: el modelo ONNX exporta solo los logits."
            )
        x = preprocess_bgr_image(image, self.image_size)
        vec = self._embed_torch(model, x)[0]
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        return vec.astype(float).tolist()

    # ------------------------------------------------------------------
    # Inferencia compartida (la usan DetectionService y la evaluacion)
    # ------------------------------------------------------------------

    def _to_device(self, model: nn.Module) -> nn.Module:
        if next(model.parameters()).device != self.device:
            model.to(self.device)
        return model.eval()

    def _logits(self, model: Any, x: torch.Tensor) -> np.ndarray:
        """Logits (batch, num_clases) de un modelo .pth (nn.Module) o .onnx (InferenceSession)."""
        if isinstance(model, onnxruntime.InferenceSession):
            return model.run(None, {model.get_inputs()[0].name: x.numpy()})[0]
        model = self._to_device(model)
        with torch.no_grad():
            return model(x.to(self.device)).float().cpu().numpy()

    def _embed_torch(self, model: nn.Module, x: torch.Tensor) -> np.ndarray:
        model = self._to_device(model)
        x = x.to(self.device)
        with torch.no_grad():
            if hasattr(model, "embed"):  # CNN propia
                feats = model.embed(x)
            elif hasattr(model, "avgpool") and hasattr(model, "fc"):  # torchvision ResNet
                feats = model.maxpool(model.relu(model.bn1(model.conv1(x))))
                feats = model.avgpool(model.layer4(model.layer3(model.layer2(model.layer1(feats)))))
                feats = torch.flatten(feats, 1)
            else:
                raise ValueError(f"No se como extraer embeddings de {type(model).__name__}")
        return feats.float().cpu().numpy()

    def class_names(self, model: Any | None = None) -> list[str]:
        """Lista de razas (indice -> nombre) guardada junto al modelo."""
        model = model if model is not None else self.load_model()
        classes: list[str] = []
        if isinstance(model, onnxruntime.InferenceSession):
            raw = model.get_modelmeta().custom_metadata_map.get("classes")
            classes = json.loads(raw) if raw else []
        else:
            classes = list(getattr(model, "classes", []) or [])
        if not classes:
            logger.warning("El checkpoint no trae la lista de razas: se usa class_names.json de los splits")
            classes = load_splits(self.dataset_path)[1]
        return classes

    def predict_proba(self, image: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Probabilidades softmax (num_clases,) y nombres de raza para una imagen BGR."""
        model = self.load_model()
        logits = self._logits(model, preprocess_bgr_image(image, self.image_size))[0]
        exp = np.exp(logits - logits.max())
        return exp / exp.sum(), self.class_names(model)

    def predict_dataframe(
        self, df: pd.DataFrame, root: Path | None = None, batch_size: int = 64, num_workers: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predice un DataFrame (columnas `ruta_rel` y `raza`). Devuelve (y_true, y_pred, probs)."""
        model = self.load_model()
        classes = self.class_names(model)
        ds = DogBreedDataset(df, root or self.dataset_path.parent, class_to_idx_from(classes), self.image_size)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        probs = []
        for x, _ in loader:
            logits = self._logits(model, x)
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs.append(exp / exp.sum(axis=1, keepdims=True))
        probs_arr = np.concatenate(probs)
        return np.asarray(ds.labels), probs_arr.argmax(1), probs_arr

    def evaluate_split(self, split: str = "test") -> dict[str, float]:
        """Metricas del modelo activo sobre un split ("valid" | "test") de los splits de la Parte 1."""
        df, _ = load_splits(self.dataset_path)
        sub = df[df["split"] == split]
        if sub.empty:
            raise ValueError(f"No hay imagenes en el split '{split}'")
        y_true, y_pred, _ = self.predict_dataframe(sub)
        metrics = classification_metrics(y_true, y_pred, len(self.class_names()))
        logger.info("Metricas %s en %s: %s", self.active_model_name, split, {k: round(v, 4) for k, v in metrics.items()})
        return metrics
