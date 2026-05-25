# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyTorch neural style transfer implementing Gatys et al. "A Neural Algorithm of Artistic Style." Uses VGG19 feature extractor with Gram matrix-based style loss and MSE content loss to blend content and style images.

## Key Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/ -v

# Run optimized version (recommended)
python style_transfer_optimized.py

# Run full-featured version (supports LBFGS/Adam)
python style_transfer.py

# Run with TensorBoard logging
python -c "
from style_transfer_optimized import StyleTransferOptimized
st = StyleTransferOptimized()
result = st.transfer('content.jpg', 'style.jpg', log_dir='runs/experiment1')
"

# Train fast style transfer (feed-forward, one forward pass at inference)
python fast_style_transfer.py train --content-dir ./coco --style style.jpg

# Apply trained fast style model
python fast_style_transfer.py stylize --content photo.jpg --model checkpoints/generator_final.pth --output out.jpg
```

## Project Structure

- **`utils.py`** — Foundation layer. Standalone `gram_matrix()` function for style loss, plus image I/O utilities (`load_image`, `tensor_to_image`, `save_image`, `show_images`, `batch_style_transfer`).

- **`style_transfer_model.py`** — Model components. `VGGNet` (feature extractor), `ContentLoss`, `StyleLoss`, `Normalization` module classes, plus `StyleTransferModel` wrapper with functional loss methods. Also exports `VGG_LAYERS` constant (`[0, 5, 10, 19, 28]`).

- **`style_transfer_optimized.py`** — `StyleTransferOptimized` class (recommended entry point for Gatys). Uses `VGGNet` from model layer. Pre-computes content/style features before LBFGS optimization. Content loss on conv4_1, decaying style weight per layer (`/ 4 ** i`). Optional `log_dir` for TensorBoard.

- **`style_transfer.py`** — `StyleTransfer` class (full-featured Gatys). Dynamically inserts `ContentLoss`/`StyleLoss` modules into a cloned VGG19 as named layers. Supports LBFGS and Adam optimizers. Optional `log_dir` for TensorBoard.

- **`fast_style_transfer.py`** — Feed-forward style transfer (Johnson et al. 2016). `ImageTransformNet` generator trained with perceptual loss (reuses VGGNet + gram_matrix). CLI with `train` and `stylize` subcommands. Inference is a single forward pass (~10ms on GPU).

- **`tests/`** — `test_gram.py` (Gram matrix), `test_losses.py` (ContentLoss/StyleLoss/Normalization), `test_fast_style.py` (ResidualBlock, ImageTransformNet, gram_batch, training/inference smoke tests).

## Architecture

```
utils.py (gram_matrix, image I/O)
    ^
style_transfer_model.py (VGGNet, ContentLoss, StyleLoss, Normalization)
    ^                    ^
    |                    |
style_transfer.py    style_transfer_optimized.py    fast_style_transfer.py
```

- **Gatys-style** (`style_transfer.py` / `style_transfer_optimized.py`): VGG19 frozen, optimize target image pixels directly. 30-120s per image.
- **Fast/feed-forward** (`fast_style_transfer.py`): Train `ImageTransformNet` generator once per style, then single forward pass at inference (~10ms).
- Input images resized to 512x512 (Gatys) or 256x256 crops (fast training), normalized with ImageNet stats.
- Device auto-detection: CUDA if available, else CPU.
- `transfer()` methods accept optional `log_dir` for TensorBoard loss tracking.
