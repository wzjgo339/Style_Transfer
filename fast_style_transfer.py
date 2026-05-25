"""
Fast Style Transfer (Johnson et al. 2016).

Trains a feed-forward image transformation network for real-time style transfer.
After training, stylization is a single forward pass (~10ms on GPU).

Usage:
    python fast_style_transfer.py train --content-dir ./coco --style style.jpg
    python fast_style_transfer.py stylize --content photo.jpg --model generator.pth --output out.jpg
"""

import os
import time
import itertools
import argparse
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from utils import gram_matrix
from style_transfer_model import VGGNet, VGG_LAYERS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# VGG_LAYERS index for content loss (conv4_1)
CONTENT_LAYER = 3

# Image extensions that ContentDataset recognises
_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _get_image_files(root_dir):
    """Recursively collect all image file paths under *root_dir*."""
    files = []
    root = Path(root_dir)
    if not root.is_dir():
        return files
    for path in root.rglob('*'):
        if path.suffix.lower() in _IMAGE_EXTENSIONS:
            files.append(str(path))
    return sorted(files)


def imagenet_normalize(tensor):
    """Apply ImageNet normalisation to a batched tensor ``(B, 3, H, W)``."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    return (tensor - mean) / std


def gram_batch(x, normalized=False):
    """Compute per-sample Gram matrices for a batched tensor.

    Unlike ``utils.gram_matrix`` (which collapses batch→feature dim), this
    preserves the batch axis, returning ``(B, C, C)`` so that batched outputs
    can be compared with single-image style targets via broadcasting.

    When *normalized* is True, each Gram matrix is L2-normalized (divided by
    its Frobenius norm), making the loss scale-invariant.  This prevents the
    generator from "cheating" by suppressing feature magnitudes.
    """
    B, C, H, W = x.size()
    features = x.view(B, C, H * W)
    gram = torch.bmm(features, features.transpose(1, 2))
    gram = gram.div(C * H * W)
    if normalized:
        norm = gram.norm(dim=(1, 2), keepdim=True)
        gram = gram / (norm + 1e-8)
    return gram


def total_variation_loss(img):
    """Spatial smoothness regularisation.

    Returns the mean of the absolute horizontal and vertical pixel differences.
    """
    dh = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
    dw = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
    return dh + dw


def compute_style_targets(vgg, style_tensor):
    """Pre-compute Gram-matrix targets at all 5 VGG layers for the style image.

    Args:
        vgg: Frozen ``VGGNet`` in eval mode.
        style_tensor: ``(1, 3, H, W)`` tensor in ``[0, 1]``.

    Returns:
        List of 5 tensors, each of shape ``(C_i, C_i)`` (detached).
    """
    with torch.no_grad():
        features = vgg(imagenet_normalize(style_tensor))
    return [gram_batch(f, normalized=True).squeeze(0).detach() for f in features]


def load_style_image(path, size=256):
    """Load a style image, resize+crop to *size*, return ``(1, 3, size, size)``."""
    img = Image.open(path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize(size, Image.LANCZOS),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    return transform(img).unsqueeze(0)


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    """Residual block with two Conv-InstanceNorm-ReLU paths and a skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.in1 = nn.InstanceNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.in2 = nn.InstanceNorm2d(channels)

    def forward(self, x):
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        return x + out


class ImageTransformNet(nn.Module):
    """Feed-forward image transformation network (Johnson et al. 2016).

    Fully convolutional — accepts any ``(B, 3, H, W)`` input.
    Output is in ``[0, 1]`` range.
    """

    def __init__(self):
        super().__init__()

        # Downsampling
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 9, padding=4),
            nn.InstanceNorm2d(32),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
        )

        # Residual blocks
        self.resblocks = nn.Sequential(*[ResidualBlock(128) for _ in range(5)])

        # Upsampling
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(),
        )
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(32),
            nn.ReLU(),
        )

        # Output
        self.conv4 = nn.Sequential(
            nn.Conv2d(32, 3, 9, padding=4),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.resblocks(x)
        x = self.deconv1(x)
        x = self.deconv2(x)
        x = self.conv4(x)
        # Tanh → [-1, 1]; rescale to [0, 1]
        return (x + 1) / 2


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ContentDataset(Dataset):
    """Dataset of content images for training the generator."""

    def __init__(self, content_dir, image_size=256):
        self.files = _get_image_files(content_dir)
        if not self.files:
            raise ValueError(
                f'No images found in {content_dir}. '
                f'Supported extensions: {", ".join(sorted(_IMAGE_EXTENSIONS))}'
            )

        self.transform = transforms.Compose([
            transforms.Resize(image_size + 30, Image.LANCZOS),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        for _ in range(5):  # try up to 5 times on error
            try:
                img = Image.open(self.files[idx]).convert('RGB')
                return self.transform(img)
            except Exception:
                # pick a random replacement index
                idx = torch.randint(0, len(self.files), ()).item()
        # final fallback — return a blank image
        return torch.zeros(3, self.transform.transforms[1].size,
                           self.transform.transforms[1].size)


# ---------------------------------------------------------------------------
# Trainer / Styliser
# ---------------------------------------------------------------------------


class FastStyleTransfer:
    """High-level interface for training and inference.

    Example::

        st = FastStyleTransfer()
        st.train(content_dir='./coco', style_path='vangogh.jpg')
        st.stylize(content_path='photo.jpg', model_path='checkpoints/generator_final.pth')
    """

    def __init__(self, device=None):
        self.device = (
            torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            if device is None else torch.device(device)
        )
        self.vgg = VGGNet().to(self.device).eval()
        for p in self.vgg.parameters():
            p.requires_grad = False

    # -- training -----------------------------------------------------------

    def train(self, content_dir, style_path, output_dir='checkpoints',
              num_iterations=40000, batch_size=4, image_size=256,
              content_weight=1.0, style_weight=1e5, tv_weight=1e-6,
              lr=1e-3, log_interval=100, checkpoint_interval=1000,
              resume_from=None):
        """Train an ``ImageTransformNet`` for a single style.

        Args:
            content_dir: Directory of content training images.
            style_path: Path to the style image.
            output_dir: Where to save checkpoints.
            num_iterations: Total training iterations.
            batch_size: Images per batch.
            image_size: Spatial size for training crops.
            content_weight: Content loss scale.
            style_weight: Style loss scale.
            tv_weight: Total variation regularisation scale.
            lr: Adam learning rate.
            log_interval: Steps between console logs.
            checkpoint_interval: Steps between model saves.
            resume_from: Path to a checkpoint to resume training from.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Dataset
        dataset = ContentDataset(content_dir, image_size=image_size)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            drop_last=True)
        print(f'Training images: {len(dataset)}   Batch size: {batch_size}   '
              f'Iterations: {num_iterations}   Device: {self.device}')

        # Style targets
        style_tensor = load_style_image(style_path, size=image_size).to(self.device)
        style_targets = compute_style_targets(self.vgg, style_tensor)
        print(f'Style: {style_path}')

        # Generator & optimizer
        generator = ImageTransformNet().to(self.device)
        optimizer = optim.Adam(generator.parameters(), lr=lr)

        # Resume from checkpoint
        start_step = 1
        if resume_from:
            state = torch.load(resume_from, map_location=self.device)
            generator.load_state_dict(state)
            # Extract step number from filename like "generator_10000.pth"
            stem = os.path.splitext(os.path.basename(resume_from))[0]
            if stem.startswith('generator_') and stem != 'generator_final':
                start_step = int(stem.split('_')[1]) + 1
            print(f'Resumed from {resume_from} (step {start_step})')
            if start_step > num_iterations:
                print(f'Checkpoint step ({start_step-1}) >= total iterations, nothing to do.')
                return generator

        # Training loop
        data_iter = itertools.cycle(loader)
        start_time = time.time()

        for step in range(start_step, num_iterations + 1):
            content_batch = next(data_iter).to(self.device)

            # Forward
            stylized = generator(content_batch)

            # Perceptual loss
            with torch.no_grad():
                content_feats = self.vgg(imagenet_normalize(content_batch))
            stylized_feats = self.vgg(imagenet_normalize(stylized))

            # Content loss (conv4_1)
            c_loss = F.mse_loss(stylized_feats[CONTENT_LAYER],
                                content_feats[CONTENT_LAYER])

            # Style loss (all 5 layers with /4**i decay)
            s_loss = 0.0
            for i in range(5):
                gen_gram = gram_batch(stylized_feats[i], normalized=True)
                # style_targets[i] is (C, C); broadcasting to (B, C, C)
                s_loss += F.mse_loss(gen_gram, style_targets[i].unsqueeze(0).expand_as(gen_gram)) / (4 ** i)

            # TV loss
            tv_loss = total_variation_loss(stylized)

            total_loss = (content_weight * c_loss
                          + style_weight * s_loss
                          + tv_weight * tv_loss)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            # Logging
            if step % log_interval == 0 or step == 1:
                elapsed = time.time() - start_time
                print(f'Iter {step:6d}/{num_iterations}  '
                      f'content={c_loss.item():.2f}  '
                      f'style={s_loss.item():.2f}  '
                      f'tv={tv_loss.item():.4f}  '
                      f'total={total_loss.item():.2f}  '
                      f'({elapsed:.0f}s)')

            # Checkpoint
            if step % checkpoint_interval == 0:
                path = os.path.join(output_dir, f'generator_{step}.pth')
                torch.save(generator.state_dict(), path)
                print(f'Checkpoint saved: {path}')

        # Final save
        final_path = os.path.join(output_dir, 'generator_final.pth')
        torch.save(generator.state_dict(), final_path)
        elapsed = time.time() - start_time
        print(f'Done!  Total time: {elapsed:.0f}s  Final model: {final_path}')
        return generator

    # -- inference ----------------------------------------------------------

    def stylize(self, content_path, model_path, output_path):
        """Apply a trained style model to a content image.

        Args:
            content_path: Path to the content image.
            model_path: Path to a saved ``ImageTransformNet`` checkpoint.
            output_path: Where to write the stylised image.
        """
        # Load generator
        generator = ImageTransformNet().to(self.device).eval()
        state = torch.load(model_path, map_location=self.device)
        generator.load_state_dict(state)

        # Load content image
        img = Image.open(content_path).convert('RGB')
        input_tensor = transforms.ToTensor()(img).unsqueeze(0).to(self.device)

        # Stylise
        with torch.no_grad():
            output = generator(input_tensor)

        # Resize back to original if the generator changed spatial dims
        if output.shape[-2:] != input_tensor.shape[-2:]:
            output = F.interpolate(output, size=input_tensor.shape[-2:],
                                   mode='bilinear', align_corners=False)

        # Save
        out_img = transforms.ToPILImage()(output.cpu().squeeze(0).clamp(0, 1))
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        out_img.save(output_path)
        print(f'Saved: {output_path}')
        return out_img


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Fast Style Transfer (Johnson et al. 2016)')
    sub = parser.add_subparsers(dest='command')
    sub.required = True

    # --- train ---
    t = sub.add_parser('train', help='Train a style transfer model')
    t.add_argument('--content-dir', required=True,
                   help='Directory of content training images')
    t.add_argument('--style', required=True,
                   help='Path to the style image')
    t.add_argument('--output-dir', default='checkpoints',
                   help='Where to save checkpoints')
    t.add_argument('--iterations', type=int, default=40000)
    t.add_argument('--batch-size', type=int, default=4)
    t.add_argument('--image-size', type=int, default=256)
    t.add_argument('--lr', type=float, default=1e-3)
    t.add_argument('--content-weight', type=float, default=1.0)
    t.add_argument('--style-weight', type=float, default=1e5)
    t.add_argument('--tv-weight', type=float, default=1e-6)
    t.add_argument('--log-interval', type=int, default=100)
    t.add_argument('--checkpoint-interval', type=int, default=1000)
    t.add_argument('--resume', default=None,
                   help='Resume from a checkpoint (e.g. checkpoints/generator_10000.pth)')

    # --- stylize ---
    s = sub.add_parser('stylize', help='Apply style to an image')
    s.add_argument('--content', required=True, help='Content image path')
    s.add_argument('--model', required=True,
                   help='Trained generator checkpoint (.pth)')
    s.add_argument('--output', default='stylized_output.jpg',
                   help='Output image path')

    return parser.parse_args(argv)


def main():
    args = parse_args()

    st = FastStyleTransfer()

    if args.command == 'train':
        st.train(
            content_dir=args.content_dir,
            style_path=args.style,
            output_dir=args.output_dir,
            num_iterations=args.iterations,
            batch_size=args.batch_size,
            image_size=args.image_size,
            content_weight=args.content_weight,
            style_weight=args.style_weight,
            tv_weight=args.tv_weight,
            lr=args.lr,
            log_interval=args.log_interval,
            checkpoint_interval=args.checkpoint_interval,
            resume_from=args.resume,
        )
    else:  # stylize
        st.stylize(
            content_path=args.content,
            model_path=args.model,
            output_path=args.output,
        )


if __name__ == '__main__':
    main()
