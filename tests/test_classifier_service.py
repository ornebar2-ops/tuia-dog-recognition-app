from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from lib.services.classifier_service import ClassifierService

CLASSES = sorted(["Alpha Hound", "Beta Terrier", "Gamma Collie", "Delta Pug"])


def make_classifier(fake_data, tmp_path, active="resnet18_finetuned"):
    return ClassifierService(
        checkpoints={"resnet18_finetuned": tmp_path / "models" / "resnet18_finetuned.pth",
                     "cnn_custom": tmp_path / "models" / "cnn_custom.pth"},
        image_size=224, dataset_path=fake_data / "dataset", output_path=tmp_path / "output", active_model=active,
    )


@pytest.fixture(scope="module")
def trained(fake_data, tmp_path_factory):
    """Entrena un par de epocas ambos modelos (sin pesos preentrenados, en CPU)."""
    tmp = tmp_path_factory.mktemp("run")
    out = {}
    import torchvision.models as models
    original = models.resnet18
    models.resnet18 = lambda weights=None, **kw: original(weights=None, **kw)
    try:
        for name, overrides in (("resnet18_finetuned", dict(epochs=2, batch_size=16, num_workers=0)),
                                ("cnn_custom", dict(epochs=2, batch_size=16, num_workers=0, embedding_dim=512))):
            clf = make_classifier(fake_data, tmp, name)
            clf.set_hparams(**overrides)
            clf.train_classifier()
            out[name] = clf
    finally:
        models.resnet18 = original
    return out


@pytest.mark.parametrize("name", ["resnet18_finetuned", "cnn_custom"])
def test_checkpoint_is_full_model_with_classes_and_loads_like_the_app(trained, name):
    clf = trained[name]
    assert clf.checkpoints[name].exists()
    # Como el backend: instancia nueva + load_model (torch.load weights_only=False)
    fresh = ClassifierService(clf.checkpoints, 224, clf.dataset_path, clf.output_path, name)
    model = fresh.load_model()
    assert isinstance(model, torch.nn.Module)
    assert model.classes == CLASSES  # nombres normalizados y en el orden de class_names.json
    assert fresh.class_names() == CLASSES


@pytest.mark.parametrize("name", ["resnet18_finetuned", "cnn_custom"])
def test_history_json_has_curves(trained, name):
    clf = trained[name]
    data = json.loads(clf.history_path().read_text())
    assert set(data["history"]) >= {"train_loss", "train_acc", "val_loss", "val_acc"}
    assert len(data["history"]["val_acc"]) == 2 and 1 <= data["best_epoch"] <= 2


@pytest.mark.parametrize("name", ["resnet18_finetuned", "cnn_custom"])
def test_evaluate_classifier_returns_the_five_metrics(trained, name):
    metrics = trained[name].evaluate_classifier()
    assert set(metrics) == {"accuracy", "precision", "recall", "specificity", "f1"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


@pytest.mark.parametrize("name", ["resnet18_finetuned", "cnn_custom"])
def test_extract_custom_embedding_dim_norm_and_floats(trained, name):
    clf = trained[name]
    image = np.random.default_rng(1).integers(0, 255, (90, 300, 3), dtype=np.uint8)  # recorte alargado
    emb = clf.extract_custom_embedding(image)
    assert len(emb) == 512 and all(type(v) is float for v in emb)
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)


def test_embedding_matches_penultimate_layer_of_resnet(trained):
    """El embedding debe ser exactamente la entrada de la fc (avgpool), antes de normalizar."""
    clf = trained["resnet18_finetuned"]
    model = clf.load_model().cpu().eval()
    from lib.preprocessing import preprocess_bgr_image
    image = np.random.default_rng(2).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    x = preprocess_bgr_image(image, 224)
    captured = {}
    handle = model.fc.register_forward_hook(lambda m, i, o: captured.setdefault("x", i[0].detach()))
    with torch.no_grad():
        model(x)
    handle.remove()
    expected = captured["x"][0].numpy()
    expected = expected / np.linalg.norm(expected)
    got = np.asarray(clf.extract_custom_embedding(image))
    np.testing.assert_allclose(got, expected, atol=1e-5)
    clf.load_model().to(clf.device)


def test_predict_proba_is_a_distribution(trained):
    probs, classes = trained["cnn_custom"].predict_proba(np.zeros((50, 80, 3), np.uint8))
    assert classes == CLASSES and probs.shape == (4,) and probs.sum() == pytest.approx(1.0, abs=1e-5)


def test_set_hparams_rejects_unknown_keys(fake_data, tmp_path):
    with pytest.raises(ValueError):
        make_classifier(fake_data, tmp_path).set_hparams(learning_rte=1)


def test_missing_checkpoint_fails_with_clear_message(fake_data, tmp_path):
    with pytest.raises(ValueError, match="Checkpoint not found"):
        make_classifier(fake_data, tmp_path).extract_custom_embedding(np.zeros((10, 10, 3), np.uint8))
