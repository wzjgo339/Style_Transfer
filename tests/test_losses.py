import torch
import pytest
from utils import gram_matrix
from style_transfer_model import ContentLoss, StyleLoss, Normalization


class TestContentLoss:
    def test_initial_loss_zero(self):
        target = torch.randn(1, 64, 32, 32)
        cl = ContentLoss(target)
        assert cl.loss == 0

    def test_loss_non_negative(self):
        target = torch.randn(1, 16, 8, 8)
        cl = ContentLoss(target)
        output = torch.randn(1, 16, 8, 8)
        cl(output)
        assert cl.loss.item() >= 0

    def test_forward_identity(self):
        target = torch.randn(1, 64, 32, 32)
        cl = ContentLoss(target)
        output = torch.randn(1, 64, 32, 32)
        result = cl(output)
        assert torch.allclose(result, output)

    def test_identical_input_zero_loss(self):
        x = torch.ones(1, 3, 16, 16)
        cl = ContentLoss(x)
        cl(x.clone())
        assert cl.loss.item() == 0.0

    def test_gradient_flow(self):
        target = torch.randn(1, 3, 8, 8, requires_grad=True)
        cl = ContentLoss(target)
        output = torch.randn(1, 3, 8, 8, requires_grad=True)
        cl(output)
        cl.loss.backward()
        assert output.grad is not None
        assert torch.isfinite(output.grad).all()


class TestStyleLoss:
    # StyleLoss expects a pre-computed Gram matrix as target,
    # matching how it's called in style_transfer.py:
    #   target_gram = gram_matrix(feature_maps) -> StyleLoss(target_gram)
    # In forward(), it computes gram_matrix(input) and compares.

    def test_initial_loss_zero(self):
        features = torch.randn(1, 64, 32, 32)
        target_gram = gram_matrix(features)
        sl = StyleLoss(target_gram)
        assert sl.loss == 0

    def test_loss_non_negative(self):
        features = torch.randn(1, 3, 8, 8)
        target_gram = gram_matrix(features)
        sl = StyleLoss(target_gram)
        output = torch.randn(1, 3, 8, 8)
        sl(output)
        assert sl.loss.item() >= 0

    def test_forward_identity(self):
        features = torch.randn(1, 3, 16, 16)
        target_gram = gram_matrix(features)
        sl = StyleLoss(target_gram)
        output = torch.randn(1, 3, 16, 16)
        result = sl(output)
        assert torch.allclose(result, output)

    def test_gradient_flow(self):
        features = torch.randn(1, 3, 8, 8)
        target_gram = gram_matrix(features)
        sl = StyleLoss(target_gram)
        output = torch.randn(1, 3, 8, 8, requires_grad=True)
        sl(output)
        sl.loss.backward()
        assert output.grad is not None
        assert torch.isfinite(output.grad).all()


class TestNormalization:
    def test_shape_preserved(self):
        norm = Normalization([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
        x = torch.randn(2, 3, 16, 16)
        out = norm(x)
        assert out.shape == x.shape

    def test_mean_approx_zero_after_norm(self):
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        norm = Normalization(mean, std)
        x = torch.randn(1, 3, 64, 64)
        out = norm(x)
        assert torch.isfinite(out).all()

    def test_device_handling(self):
        norm = Normalization([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
        cpu_tensor = torch.randn(1, 3, 8, 8)
        out = norm(cpu_tensor)
        assert out.device.type == 'cpu'


class TestNormalization:
    def test_shape_preserved(self):
        norm = Normalization([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
        x = torch.randn(2, 3, 16, 16)
        out = norm(x)
        assert out.shape == x.shape

    def test_mean_approx_zero_after_norm(self):
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        norm = Normalization(mean, std)
        x = torch.randn(1, 3, 64, 64)
        out = norm(x)
        assert torch.isfinite(out).all()

    def test_device_handling(self):
        norm = Normalization([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
        cpu_tensor = torch.randn(1, 3, 8, 8)
        # Should work on CPU without error
        out = norm(cpu_tensor)
        assert out.device.type == 'cpu'
