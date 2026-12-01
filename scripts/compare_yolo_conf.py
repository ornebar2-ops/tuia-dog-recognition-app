"""Compara 2 o 3 valores de YOLO_CONF_THRESHOLD (Etapa 3) sobre el conjunto independiente.

Cuenta cuantos perros detecta YOLO en cada imagen de `complex/` (varios perros, con la
cantidad real en metadata.csv) y de `no_dog/` (sin perros: toda deteccion es un falso
positivo), para cada umbral de confianza. Usa el mismo detector y la misma clase que la app
(YOLO_MODEL, YOLO_DOG_CLASS_ID del .env).

Uso (con el conjunto independiente descargado en data/independent/):
    python scripts/compare_yolo_conf.py --root data/independent --thresholds 0.15 0.25 0.40

Dentro de Docker:
    docker compose exec backend python /scripts/compare_yolo_conf.py --root data/independent
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if not (SRC / "lib").is_dir():
    ROOT = SRC = Path.cwd()
sys.path.insert(0, str(SRC))
os.chdir(SRC if (SRC / ".env").is_file() else ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/independent", help="Carpeta con complex/, no_dog/ y metadata.csv")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.15, 0.25, 0.40])
    args = parser.parse_args()

    import pandas as pd
    from ultralytics import YOLO

    from lib.config import settings

    root = Path(args.root)
    meta = pd.read_csv(root / "metadata.csv", dtype=str).fillna("")
    meta = meta[meta["subset"].isin(["complex", "no_dog"])]
    meta = meta[[(root / s / f).is_file() for s, f in zip(meta["subset"], meta["filename"])]]
    if meta.empty:
        sys.exit(f"No se encontraron imagenes complex/no_dog en {root}")

    model = YOLO(str(settings.yolo_model))
    low = min(args.thresholds)
    rows = []
    for _, r in meta.iterrows():
        res = model.predict(str(root / r["subset"] / r["filename"]), conf=low, verbose=False)[0]
        confs = [float(c) for c, k in zip(res.boxes.conf, res.boxes.cls) if int(k) == settings.yolo_dog_class_id]
        row = {"subset": r["subset"], "imagen": r["filename"], "perros reales": int(r["n_dogs"] or 0)}
        for t in args.thresholds:
            row[f"conf {t:.2f}"] = sum(c >= t for c in confs)
        rows.append(row)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nResumen por umbral:")
    complex_ = df[df["subset"] == "complex"]
    nodog = df[df["subset"] == "no_dog"]
    for t in args.thresholds:
        col = f"conf {t:.2f}"
        exactas = int((complex_[col] == complex_["perros reales"]).sum())
        faltan = int((complex_["perros reales"] - complex_[col]).clip(lower=0).sum())
        sobran = int((complex_[col] - complex_["perros reales"]).clip(lower=0).sum())
        fp = int(nodog[col].sum())
        print(f"  {col}: complex con la cantidad exacta {exactas}/{len(complex_)} | "
              f"perros no detectados {faltan} | detecciones de mas {sobran} | "
              f"detecciones en no_dog {fp}/{len(nodog)} imagenes")


if __name__ == "__main__":
    main()
