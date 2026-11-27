"""Metricas de clasificacion multiclase (Etapa 2) construidas sobre `lib.evaluation.metrics`.

Precision, recall y F1 se promedian por clase (macro). La especificidad de cada clase se calcula
one-vs-rest (TN / (TN + FP)) y luego se promedia.
"""
from __future__ import annotations

import numpy as np

from lib.evaluation.metrics import precision_recall_f1, specificity


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Matriz de confusion (filas = real, columnas = predicho)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    idx = y_true * num_classes + y_pred
    return np.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


def per_class_metrics(cm: np.ndarray) -> dict[str, np.ndarray]:
    """TP/FP/FN/TN, precision, recall, f1, especificidad y soporte de cada clase a partir de `cm`."""
    tp = np.diag(cm).astype(np.int64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    n = len(tp)
    prec, rec, f1, spec = (np.zeros(n) for _ in range(4))
    for c in range(n):
        prec[c], rec[c], f1[c] = precision_recall_f1(int(tp[c]), int(fp[c]), int(fn[c]))
        spec[c] = specificity(int(tn[c]), int(fp[c]))
    return {
        "precision": prec, "recall": rec, "f1": f1, "specificity": spec,
        "support": cm.sum(axis=1), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, present_only: bool = True
) -> dict[str, float]:
    """accuracy + precision / recall / specificity / f1 macro.

    `present_only=True` promedia solo las clases que aparecen en `y_true`: en el conjunto
    independiente (sin todas las razas) una clase ausente tendria recall 0 por construccion y
    distorsionaria el promedio. En `test` (10 imagenes por raza) coincide con el macro de las 70.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix_np(y_true, y_pred, num_classes)
    pc = per_class_metrics(cm)
    mask = pc["support"] > 0 if present_only else np.ones(num_classes, dtype=bool)
    return {
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "precision": float(pc["precision"][mask].mean()),
        "recall": float(pc["recall"][mask].mean()),
        "specificity": float(pc["specificity"][mask].mean()),
        "f1": float(pc["f1"][mask].mean()),
    }
