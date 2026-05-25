import os
import tempfile
import torch
import pytest
from PIL import Image
from fast_style_transfer import (
    ResidualBlock,
    ImageTransformNet,
    ContentDataset,
    gram_batch,
    total_variation_loss,
    imagenet_normalize,
    compute_style_targets,
    load_style_image,
    FastStyleTransfer,
)
from utils import gram_matrix
from style_transfer_model import VGGNet


# ===================================================================
# ResidualBlock
# ===================================================================

class TestResidualBlock:
    def test_output_shape(self):
        block = ResidualBlock(128)
        x = torch.randn(2, 128, 16, 16)
        out = block(x)
        assert out.shape == x.shape

    def test_gradient_flow(self):
        block = ResidualBlock(64)
        x = torch.randn(1, 64, 8, 8, requires_grad=True)
        out = block(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_identity_with_zero_conv_init(self):
        """With random input, residual should preserve shape and non-NaN."""
        block = ResidualBlock(32)
        x = torch.randn(4, 32, 32, 32)
        out = block(x)
        assert torch.isfinite(out).all()


# ===================================================================
# ImageTransformNet
# ===================================================================

class TestImageTransformNet:
    def setup_method(self):
        self.net = ImageTransformNet()

    def test_output_range(self):
        x = torch.randn(1, 3, 64, 64)
        out = self.net(x)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_output_shape_256(self):
        x = torch.randn(1, 3, 256, 256)
        out = self.net(x)
        assert out.shape == (1, 3, 256, 256)

    def test_arbitrary_size(self):
        x = torch.randn(1, 3, 512, 384)
        out = self.net(x)
        assert out.shape == (1, 3, 512, 384)

    def test_batch_output(self):
        x = torch.randn(4, 3, 128, 128)
        out = self.net(x)
        assert out.shape == (4, 3, 128, 128)

    def test_small_size(self):
        """Test with an image smaller than typical training crop."""
        x = torch.randn(1, 3, 100, 100)
        out = self.net(x)
        assert out.shape == (1, 3, 100, 100)

    def test_gradient_flow(self):
        x = torch.randn(1, 3, 64, 64, requires_grad=True)
        out = self.net(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


# ===================================================================
# gram_batch
# ===================================================================

class TestGramBatch:
    def test_vs_utils_gram_single(self):
        """With B=1, gram_batch should match utils.gram_matrix."""
        x = torch.randn(1, 64, 32, 32)
        g_ref = gram_matrix(x)          # (64, 64)
        g_batch = gram_batch(x)         # (1, 64, 64)
        assert g_batch.shape == (1, 64, 64)
        assert torch.allclose(g_batch.squeeze(0), g_ref)

    def test_batch_shape(self):
        x = torch.randn(4, 3, 16, 16)
        g = gram_batch(x)
        assert g.shape == (4, 3, 3)

    def test_symmetric(self):
        x = torch.randn(2, 8, 8, 8)
        g = gram_batch(x)
        for i in range(2):
            assert torch.allclose(g[i], g[i].t())

    def test_zero_input(self):
        x = torch.zeros(2, 3, 4, 4)
        g = gram_batch(x)
        assert torch.allclose(g, torch.zeros(2, 3, 3))


# ===================================================================
# total_variation_loss
# ===================================================================

class TestTotalVariation:
    def test_non_negative(self):
        x = torch.randn(2, 3, 16, 16)
        loss = total_variation_loss(x)
        assert loss.item() >= 0

    def test_constant_image_zero(self):
        x = torch.ones(2, 3, 16, 16)
        loss = total_variation_loss(x)
        assert loss.item() == 0.0

    def test_smooth_lower_than_noisy(self):
        smooth = torch.full((1, 3, 32, 32), 0.5)
        noisy = torch.randn(1, 3, 32, 32)
        assert total_variation_loss(smooth) < total_variation_loss(noisy)


# ===================================================================
# imagenet_normalize
# ===================================================================

class TestImageNetNormalize:
    def test_output_shape(self):
        x = torch.randn(4, 3, 64, 64)
        out = imagenet_normalize(x)
        assert out.shape == x.shape

    def test_finite_output(self):
        x = torch.randn(2, 3, 32, 32)
        out = imagenet_normalize(x)
        assert torch.isfinite(out).all()


# ===================================================================
# Dataset
# ===================================================================

class TestContentDataset:
    def test_empty_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match='No images found'):
                ContentDataset(tmp)

    def test_single_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'test.jpg')
            img = Image.new('RGB', (300, 300), color='red')
            img.save(path)
            ds = ContentDataset(tmp, image_size=64)
            assert len(ds) == 1
            item = ds[0]
            assert item.shape == (3, 64, 64)
            assert item.min() >= 0.0
            assert item.max() <= 1.0


# ===================================================================
# Integration: compute_style_targets + load_style_image
# ===================================================================

class TestStyleTargets:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.vgg = VGGNet().eval()
        for p in self.vgg.parameters():
            p.requires_grad = False

    def test_returns_five_targets(self):
        style_tensor = torch.randn(1, 3, 256, 256).clamp(0, 1)
        targets = compute_style_targets(self.vgg, style_tensor)
        assert len(targets) == 5
        for t in targets:
            assert t.dim() == 2  # (C, C)
            assert not t.requires_grad

    def test_load_style_image_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'style.png')
            Image.new('RGB', (400, 300), color='blue').save(path)
            t = load_style_image(path, size=128)
            assert t.shape == (1, 3, 128, 128)


# ===================================================================
# Integration: FastStyleTransfer short training sanity
# ===================================================================

class TestFastStyleTransfer:
    def test_stylize_creates_output(self):
        """Verify the inference pipeline runs without error and produces a file."""
        with tempfile.TemporaryDirectory() as tmp:
            # Create a minimal generator checkpoint
            net = ImageTransformNet()
            ckpt_path = os.path.join(tmp, 'gen.pth')
            torch.save(net.state_dict(), ckpt_path)

            # Create a tiny content image
            content_path = os.path.join(tmp, 'content.jpg')
            Image.new('RGB', (64, 48), color='green').save(content_path)

            output_path = os.path.join(tmp, 'out.jpg')
            st = FastStyleTransfer(device='cpu')
            st.stylize(content_path, ckpt_path, output_path)
            assert os.path.exists(output_path)

    def test_training_smoke(self):
        """Run a tiny training loop (5 iters) to catch obvious errors."""
        with tempfile.TemporaryDirectory() as tmp:
            # A single training image
            img_path = os.path.join(tmp, 'train.jpg')
            Image.new('RGB', (300, 300), color='gray').save(img_path)

            # A style image
            style_path = os.path.join(tmp, 'style.jpg')
            Image.new('RGB', (200, 200), color='blue').save(style_path)

            st = FastStyleTransfer(device='cpu')
            generator = st.train(
                content_dir=tmp,
                style_path=style_path,
                output_dir=tmp,
                num_iterations=5,
                batch_size=1,
                image_size=64,
                log_interval=1,
                checkpoint_interval=5,
            )
            assert generator is not None
            # Check a checkpoint was created
            ckpt = os.path.join(tmp, 'generator_5.pth')
            assert os.path.exists(ckpt)

            # Now stylize with the trained model
            out_path = os.path.join(tmp, 'result.jpg')
            st.stylize(img_path, ckpt, out_path)
            assert os.path.exists(out_path)
