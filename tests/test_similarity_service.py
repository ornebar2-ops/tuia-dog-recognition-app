from __future__ import annotations

import numpy as np
import pytest

from lib.schemas import EmbeddingRecord, Neighbor
from lib.services.similarity_service import SimilarityService


class JsonLikeStore:
    """Store sin `search` (como el JSON): obliga al recorrido completo."""

    def __init__(self, records):
        self._records = records

    def all(self):
        return self._records

    def append(self, record):
        self._records.append(record)


class PgLikeStore(JsonLikeStore):
    """Store con `search` (como pgvector): devuelve los k mas cercanos por coseno."""

    def search(self, query, k=10):
        q = np.asarray(query)
        ranked = sorted(self._records, key=lambda r: -float(np.dot(q, np.asarray(r.embedding))))
        return ranked[:k]


def make_service(store, metric="cosine", threshold=0.5, top_k=10):
    return SimilarityService(store, metric, threshold, top_k, 224, "baseline")


def unit(v):
    v = np.asarray(v, dtype=float)
    return (v / np.linalg.norm(v)).tolist()


def records():
    vecs = {"a1": ([1, 0, 0], "A"), "a2": ([0.9, 0.1, 0], "A"), "b1": ([0, 1, 0], "B"), "c1": ([0, 0, 1], "C")}
    return [EmbeddingRecord(id_imagen=k, embedding=unit(v), path=f"{k}.jpg", breed=b) for k, (v, b) in vecs.items()]


@pytest.mark.parametrize("store_cls", [JsonLikeStore, PgLikeStore])
@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_search_orders_by_score_desc_and_respects_top_k(store_cls, metric):
    service = make_service(store_cls(records()), metric)
    result = service.search_similar_images(unit([1, 0.05, 0]), top_k=3)
    assert len(result) == 3
    assert [n.score for n in result] == sorted([n.score for n in result], reverse=True)
    assert [n.path for n in result[:2]] == ["a1.jpg", "a2.jpg"]
    assert all(n.url is None for n in result)  # la url la agrega la orquestacion


def test_search_empty_store_and_top_k_larger_than_gallery():
    assert make_service(JsonLikeStore([])).search_similar_images(unit([1, 0, 0]), 5) == []
    assert len(make_service(JsonLikeStore(records())).search_similar_images(unit([1, 0, 0]), 50)) == 4


def test_predict_weighted_vote():
    service = make_service(JsonLikeStore([]), threshold=0.1)
    neighbors = [Neighbor(path="1", breed="A", score=0.9), Neighbor(path="2", breed="B", score=0.8),
                 Neighbor(path="3", breed="B", score=0.7), Neighbor(path="4", breed="B", score=0.6)]
    breed, score = service.predict_breed_from_neighbors(neighbors)
    assert breed == "B"  # 3 votos (suma 2.1) le ganan al unico voto de A (0.9)
    assert score == pytest.approx(0.7)  # similitud media de los vecinos de B


def test_predict_unknown_cases():
    service = make_service(JsonLikeStore([]), threshold=0.6)
    assert service.predict_breed_from_neighbors([]) == ("unknown", 0.0)
    breed, score = service.predict_breed_from_neighbors([Neighbor(path="1", breed="A", score=0.5)])
    assert breed == "unknown" and score == pytest.approx(0.5)


def test_predict_normalizes_breed_whitespace():
    service = make_service(JsonLikeStore([]), threshold=0.1)
    breed, _ = service.predict_breed_from_neighbors([Neighbor(path="1", breed="American  Spaniel", score=0.9)])
    assert breed == "American Spaniel"


def test_extract_embedding_dim_norm_and_python_floats(monkeypatch, no_pretrained_download):
    service = make_service(JsonLikeStore([]))
    image = np.random.default_rng(0).integers(0, 255, (180, 320, 3), dtype=np.uint8)  # no cuadrada
    emb = service.extract_embedding(image)
    assert len(emb) == 2048
    assert all(type(v) is float for v in emb)
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)
    assert service.extract_embedding(image) == emb  # determinista (modelo en eval)
