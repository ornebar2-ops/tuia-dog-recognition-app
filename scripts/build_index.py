"""Construye la base vectorial indexando el dataset con extract_embedding (Etapa 1).

Requiere haber implementado SimilarityService.extract_embedding (o, si
EMBEDDING_MODEL != baseline, ClassifierService.extract_custom_embedding).
Si USE_PGVECTOR=true, la base de datos debe estar corriendo
(`docker compose up postgres -d`).

Por defecto indexa solo las imagenes del split pedido que quedaron en
data/splits/splits.csv (el train filtrado de 1-pre-processing.ipynb: 7.511
imagenes). Con --all-files indexa la carpeta completa del dataset, como el
script original.

Uso:
    python scripts/build_index.py [--split train] [--limit 0] [--all-files]

Dentro de Docker (con `docker compose up -d` corriendo):
    docker compose exec backend python /scripts/build_index.py [--split train]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if not (SRC / "lib").is_dir():
    # Dentro del contenedor del backend: src/ esta montado en /app (WORKDIR) y scripts/ en /scripts.
    ROOT = SRC = Path.cwd()
sys.path.insert(0, str(SRC))

# Usa la misma configuracion que el backend local (src/.env, con paths relativos a src/).
# Si src/.env no existe, se usan los defaults con paths relativos a la raiz del repo.
os.chdir(SRC if (SRC / ".env").is_file() else ROOT)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", default="train", help="Subcarpeta del dataset a indexar (train/valid/test)."
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Maximo de imagenes por raza (0 = todas)."
    )
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Indexar todos los archivos de la carpeta del split, sin filtrar con splits.csv.",
    )
    args = parser.parse_args()

    from lib.bootstrap import build_classifier, build_similarity, build_store
    from lib.config import settings

    store = build_store(settings)
    similarity = build_similarity(settings, store)

    if settings.embedding_model == "baseline":
        extractor = similarity.extract_embedding
    else:
        classifier = build_classifier(settings)
        classifier.set_active_model(settings.embedding_model)
        extractor = classifier.extract_custom_embedding
    similarity.extract_embedding = extractor  # type: ignore[method-assign]

    data_dir = settings.dataset_path.parent
    splits_csv = data_dir / "splits" / "splits.csv"
    if not args.all_files and splits_csv.is_file():
        # Galeria = solo el split filtrado (sin duplicados, borrosas ni mal expuestas).
        import pandas as pd

        df = pd.read_csv(splits_csv)
        df = df[df["split"] == args.split]
        if df.empty:
            sys.exit(f"{splits_csv} no tiene imagenes del split '{args.split}'")
        print(f"Indexando {len(df)} imagenes de '{args.split}' segun {splits_csv}")
        total = 0
        for breed, group in df.groupby("raza", sort=True):
            count = 0
            for ruta_rel in sorted(group["ruta_rel"]):
                if args.limit and count >= args.limit:
                    break
                image_path = data_dir / ruta_rel
                if not image_path.is_file():
                    print(f"  falta {image_path}, se omite")
                    continue
                similarity.index_image(
                    str(image_path),
                    breed,
                    {"split": args.split, "model": settings.embedding_model},
                )
                count += 1
                total += 1
            print(f"{breed}: {count} imagenes indexadas")
        print(f"Total: {total} embeddings almacenados (modelo: {settings.embedding_model})")
        return

    if not args.all_files:
        print(f"No se encontro {splits_csv}: se indexa la carpeta completa del split.")
    root = settings.dataset_path / args.split
    if not root.is_dir():
        sys.exit(f"No existe {root}. Descarga el dataset con scripts/download_dataset.py")

    total = 0
    for breed_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        count = 0
        for image_path in sorted(breed_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if args.limit and count >= args.limit:
                break
            similarity.index_image(
                str(image_path),
                breed_dir.name,
                {"split": args.split, "model": settings.embedding_model},
            )
            count += 1
            total += 1
        print(f"{breed_dir.name}: {count} imagenes indexadas")

    print(f"Total: {total} embeddings almacenados (modelo: {settings.embedding_model})")


if __name__ == "__main__":
    main()
