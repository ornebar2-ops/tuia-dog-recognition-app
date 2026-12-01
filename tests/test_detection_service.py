from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from lib.services.classifier_service import ClassifierService
from lib.services.detection_service import DetectionService

DOG = 16


class FakeYOLO:
    """Imita el resultado de ultralytics: boxes.xyxy / conf / cls como tensores."""

    def __init__(self, rows):
        self.rows = rows  # (x1, y1, x2, y2, conf, cls)

    def predict(self, image, conf, classes, verbose):
        rows = [r for r in self.rows if r[4] >= conf and r[5] in classes]
        if not rows:
            boxes = SimpleNamespace(xyxy=torch.zeros((0, 4)), conf=torch.zeros(0), cls=torch.zeros(0))
        else:
            t = torch.tensor(rows, dtype=torch.float32)
            boxes = SimpleNamespace(xyxy=t[:, :4], conf=t[:, 4], cls=t[:, 5])
        return [SimpleNamespace(boxes=boxes)]


@pytest.fixture(scope="module")
def classifier(fake_data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("det")
    clf = ClassifierService(
        {"resnet18_finetuned": tmp / "a.pth", "cnn_custom": tmp / "b.pth"},
        224, fake_data / "dataset", tmp / "output", "cnn_custom",
    )
    clf.set_hparams(epochs=1, batch_size=16, num_workers=0)
    clf.train_classifier()
    return clf


def make_service(classifier, rows, conf=0.25):
    service = DetectionService(classifier, "unused.pt", conf, DOG)
    service._detector = FakeYOLO(rows)  # evita cargar YOLO en los tests
    return service


def test_detect_dogs_filters_class_and_confidence_sorts_and_returns_int_pixels(classifier):
    rows = [(10.4, 20.6, 100.2, 200.9, 0.40, DOG), (5, 5, 50, 50, 0.90, DOG),
            (0, 0, 30, 30, 0.95, 0),      # persona: se descarta
            (1, 1, 20, 20, 0.10, DOG)]    # bajo el umbral: se descarta
    dets = make_service(classifier, rows).detect_dogs(np.zeros((300, 300, 3), np.uint8))
    assert [round(c, 2) for _, c in dets] == [0.9, 0.4]  # ordenadas por confianza
    assert dets[1][0] == (10, 21, 100, 201)
    assert all(type(v) is int for box, _ in dets for v in box)


def test_detect_dogs_without_dogs_returns_empty_list(classifier):
    assert make_service(classifier, []).detect_dogs(np.zeros((100, 100, 3), np.uint8)) == []


def test_classify_detected_dog_returns_known_breed_and_probability(classifier):
    breed, score = make_service(classifier, []).classify_detected_dog(np.full((37, 211, 3), 120, np.uint8))
    assert breed in classifier.class_names() and 0.0 < score <= 1.0


def test_predict_end_to_end_clips_boxes_and_writes_json(classifier, tmp_path):
    image = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    src = tmp_path / "scene.jpg"
    cv2.imwrite(str(src), image)
    rows = [(20, 30, 150, 200, 0.8, DOG), (250, 100, 400, 260, 0.6, DOG)]  # la 2da se sale de la imagen
    result_path = make_service(classifier, rows).predict(str(src), tmp_path / "out")
    data = json.loads(open(result_path).read())
    assert len(data["detections"]) == 2
    x1, y1, x2, y2 = data["detections"][1]["bbox"]
    assert x2 <= 320 and y2 <= 240  # recortada a los bordes
    assert set(data["detections"][0]) >= {"bbox", "det_score", "breed", "breed_score"}


def test_predict_without_dogs_gives_empty_detections(classifier, tmp_path):
    src = tmp_path / "empty.jpg"
    cv2.imwrite(str(src), np.zeros((64, 64, 3), np.uint8))
    data = json.loads(open(make_service(classifier, []).predict(str(src), tmp_path / "o")).read())
    assert data["detections"] == [] and data["detected_breeds"] == []
