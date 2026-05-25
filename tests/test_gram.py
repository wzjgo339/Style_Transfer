import torch
import pytest
from utils import gram_matrix


class TestGramMatrix:
    def test_shape_single_batch(self):
        x = torch.randn(1, 64, 32, 32)
        g = gram_matrix(x)
        assert g.shape == (64, 64)

    def test_shape_multi_batch(self):
        x = torch.randn(3, 16, 8, 8)
        g = gram_matrix(x)
        assert g.shape == (48, 48)

    def test_symmetric(self):
        x = torch.randn(1, 4, 16, 16)
        g = gram_matrix(x)
        assert torch.allclose(g, g.t())

    def test_non_negative_diagonal(self):
        x = torch.randn(1, 32, 8, 8)
        g = gram_matrix(x)
        assert torch.all(torch.diag(g) >= -1e-6)

    def test_zero_gram_for_zero_input(self):
        x = torch.zeros(1, 3, 4, 4)
        g = gram_matrix(x)
        assert torch.allclose(g, torch.zeros(3, 3))

    def test_gram_scale_invariance(self):
        x = torch.randn(1, 3, 8, 8)
        g1 = gram_matrix(x)
        g2 = gram_matrix(2 * x)
        assert not torch.allclose(g1, g2, atol=1e-6)

    @pytest.mark.parametrize("batch,channels,h,w", [
        (1, 1, 1, 1),
        (2, 3, 4, 5),
        (1, 128, 16, 16),
    ])
    def test_various_shapes(self, batch, channels, h, w):
        x = torch.randn(batch, channels, h, w)
        g = gram_matrix(x)
        expected_size = batch * channels
        assert g.shape == (expected_size, expected_size)
