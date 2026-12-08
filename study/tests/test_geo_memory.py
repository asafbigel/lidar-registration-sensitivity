import os
from pathlib import Path

import pytest


@pytest.fixture
def geometric_transformer(monkeypatch):
    torch = pytest.importorskip("torch")
    repository = Path(os.environ.get("LIDAR_RUNTIME", Path(__file__).parents[1])) / "third_party/GeoTransformer"
    if not repository.exists():
        pytest.skip("Optional upstream repository is not installed")
    monkeypatch.syspath_prepend(str(repository))
    from geotransformer.modules.geotransformer.geotransformer import GeometricTransformer

    return torch, GeometricTransformer


@pytest.mark.parametrize(
    "chunk_size,reduction,parallel", [(1, "max", False), (7, "max", True), (64, "mean", False)]
)
def test_chunking_preserves_features_masks_and_cross_update_order(
    geometric_transformer, chunk_size, reduction, parallel
):
    torch, cls = geometric_transformer
    from lidar_study.geo_memory import ChunkedGeometricTransformer

    torch.manual_seed(7)
    base = cls(
        32, 24, 16, 4, ["self", "cross", "self", "cross"], 4.8, 15, 3, reduction_a=reduction
    ).eval()
    base.transformer.parallel = parallel
    ref_points, src_points = torch.randn(2, 23, 3), torch.randn(2, 17, 3)
    ref_feats, src_feats = torch.randn(2, 23, 32), torch.randn(2, 17, 32)
    ref_mask, src_mask = torch.zeros(2, 23, dtype=torch.bool), torch.zeros(2, 17, dtype=torch.bool)
    ref_mask[:, -2:], src_mask[:, -3:] = True, True
    chunked = ChunkedGeometricTransformer(base, chunk_size).eval()
    with torch.inference_mode():
        expected = base(ref_points, src_points, ref_feats, src_feats, ref_mask, src_mask)
        actual = chunked(ref_points, src_points, ref_feats, src_feats, ref_mask, src_mask)
    for wanted, received in zip(expected, actual, strict=True):
        torch.testing.assert_close(received, wanted, rtol=2e-5, atol=2e-6)


def test_training_or_gradient_mode_is_rejected(geometric_transformer):
    torch, cls = geometric_transformer
    from lidar_study.geo_memory import ChunkedGeometricTransformer

    base = cls(32, 24, 16, 4, ["self"], 4.8, 15, 3).eval()
    model = ChunkedGeometricTransformer(base, 4).eval()
    with pytest.raises(RuntimeError, match="inference_mode"):
        model(
            torch.zeros(1, 5, 3), torch.zeros(1, 5, 3), torch.zeros(1, 5, 32), torch.zeros(1, 5, 32)
        )
    model.train()
    with torch.inference_mode(), pytest.raises(RuntimeError, match="eval"):
        model(
            torch.zeros(1, 5, 3), torch.zeros(1, 5, 3), torch.zeros(1, 5, 32), torch.zeros(1, 5, 32)
        )
