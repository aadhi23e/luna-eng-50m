
import torch

from luna_eng_50m.model.normalization import RMSNorm


def test_rmsnorm_output_shape():
    layer = RMSNorm(512)
    x = torch.randn(2, 16, 512)

    output = layer(x)

    assert output.shape == x.shape


def test_rmsnorm_output_is_finite():
    layer = RMSNorm(512)
    x = torch.randn(2, 16, 512)

    output = layer(x)

    assert torch.isfinite(output).all()


def test_rmsnorm_has_only_scale_parameter():
    layer = RMSNorm(512)

    parameters = list(layer.parameters())

    assert len(parameters) == 1
    assert parameters[0].shape == (512,)
