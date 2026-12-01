import torch

from lib.models.cnn_custom import CNNCustom


def test_shapes_embedding_and_param_budget():
    model = CNNCustom(num_classes=70, embedding_dim=512).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert model.embed(x).shape == (2, 512)
        assert model(x).shape == (2, 70)
    params = sum(p.numel() for p in model.parameters())
    assert 1e6 < params < 5e6  # chica a proposito: ~2.5M
