# PyTorch 风格迁移项目

高质量的神经风格迁移实现，包含两种方法：
- **Gatys 等人 (2016)** — 迭代式像素优化，每张图 30-120 秒
- **Johnson 等人 (2016)** — 前馈式快速风格迁移，训练后单次前向推理 ~10ms

## 🚀 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. Gatys 风格迁移（迭代优化）

适合单张图片的风格化，质量高但速度慢。

```bash
# 推荐版本（优化版）
python style_transfer_optimized.py

# 完整功能版（支持 LBFGS/Adam）
python style_transfer.py
```

### 3. 快速风格迁移（前馈网络）

先为每种风格训练一个生成器模型，之后推理极快。

```bash
# 训练（需要大量内容图片，如 COCO 数据集）
python fast_style_transfer.py train --content-dir ./coco --style style.jpg --iterations 40000

# 应用风格
python fast_style_transfer.py stylize --content photo.jpg --model checkpoints/generator_final.pth --output out.jpg
```

## 📁 文件说明

| 文件 | 说明 |
|------|------|
| `style_transfer_optimized.py` | **推荐使用的 Gatys 版本**，预计算特征提升效率 |
| `style_transfer.py` | 完整功能版本，支持 LBFGS 和 Adam 优化器 |
| `style_transfer_model.py` | 模型组件，包含 VGGNet 和损失函数定义 |
| `utils.py` | 工具函数：图像 I/O、Gram 矩阵计算、批量处理 |
| `fast_style_transfer.py` | Johnson 快速风格迁移：ImageTransformNet 生成器 + 训练/推理 CLI |

## ⚙️ 参数调整

### Gatys 版本

```python
# style_transfer_optimized.py
result = st.transfer(
    'content.jpg', 'style.jpg',
    steps=300,              # 优化步数
    style_weight=1e5,       # 风格权重
    content_weight=1        # 内容权重
)

# style_transfer.py
result = style_transfer.transfer(
    content_path='content.jpg', style_path='style.jpg',
    num_steps=300, style_weight=100000,
    content_weight=1, optimizer='LBFGS'
)
```

### 快速风格迁移版本

```bash
# 训练参数
python fast_style_transfer.py train \
    --content-dir ./coco \       # 内容图像目录（推荐 COCO 数据集）
    --style style.jpg \           # 风格图像
    --iterations 40000 \          # 训练迭代数
    --batch-size 4 \              # 批大小
    --image-size 256 \            # 训练图像尺寸
    --content-weight 1.0 \        # 内容损失权重
    --style-weight 1e5 \          # 风格损失权重
    --tv-weight 1e-6 \            # 总变差正则化
    --output-dir checkpoints \    # 模型保存目录
    --resume checkpoints/generator_10000.pth  # 从检查点恢复训练
```

## 🎨 两种方法对比

| 特性 | Gatys 迭代优化 | Johnson 快速迁移 |
|------|---------------|-----------------|
| 原理 | 直接优化像素 | 训练生成器网络 |
| 推理速度 | 30-120 秒/张 | ~10 毫秒/张 |
| 训练时间 | 无需训练 | 每风格 1-2 小时 |
| 适用场景 | 单张高质量输出 | 批量处理/实时应用 |
| 每风格需训练 | 否 | 是 |
| 质量 | 更高 | 接近（Gram 归一化后） |

## 🔧 高级功能

### 支持的优化器（仅 style_transfer.py）
- **LBFGS**（默认）: 质量更高，收敛更快
- **Adam**: 更稳定，适合调试

### Gatys 预设配置

| 效果 | 风格权重 | 内容权重 | 步数 | 说明 |
|------|----------|----------|------|------|
| 轻微风格 | 1e4 | 10 | 200 | 保留原貌 |
| 平衡 | 1e5 | 1 | 300 | 推荐 |
| 强风格 | 1e6 | 0.1 | 400 | 风格突出 |
| 艺术化 | 1e7 | 0.01 | 500 | 极强效果 |

### 快速风格迁移技巧

- **Gram 归一化**: 使用 L2 归一化的 Gram 矩阵计算风格损失，防止生成器通过抑制特征幅度「作弊」
- **检查点恢复**: `--resume` 参数可从上次中断处继续训练
- **数据要求**: 建议使用 COCO train2017（118K 图片）训练，效果显著优于小数据集

## 📊 性能优化

- **GPU加速**: 自动检测并使用 CUDA
- **快速推理**: Johnson 方法单次前向推理约 10ms（GPU）
- **批处理**: 支持批量风格化处理

## 🐛 故障排除

### 常见问题

1. **CUDA内存不足**: 减小图像尺寸或使用 CPU
2. **风格损失为 0**: 检查图像路径是否正确
3. **快速训练崩溃**: 数据集中可能有损坏图片，训练器会自动跳过并替换
4. **效果不明显**: 增加 `style_weight`

### 系统要求
- Python 3.7+
- PyTorch 1.9+
- 4GB+ GPU 内存（推荐）
- 8GB+ RAM

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- Gatys, L. A., et al. "A Neural Algorithm of Artistic Style" (2016)
- Johnson, J., et al. "Perceptual Losses for Real-Time Style Transfer and Super-Resolution" (2016)
- PyTorch 官方教程
- COCO 数据集 (https://cocodataset.org)
