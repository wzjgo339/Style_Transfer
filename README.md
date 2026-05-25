# PyTorch 风格迁移项目

一个高质量的基于PyTorch的神经风格迁移项目，实现了Gatys等人的经典算法。

## 🚀 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 准备图像
- `content.jpg` - 内容图像（您想要保留内容的图片）
- `style.jpg` - 风格图像（您想要应用风格的图片）

### 3. 运行风格迁移

**推荐版本（优化版）:**
```bash
python style_transfer_optimized.py
```

**完整功能版:**
```bash
python style_transfer.py
```

## 📁 文件说明

- `style_transfer_optimized.py` - **推荐使用**，优化后的简洁版本，预计算特征提升效率
- `style_transfer.py` - 完整功能版本，支持 LBFGS 和 Adam 两种优化器
- `style_transfer_model.py` - 风格迁移模型封装，包含 VGGNet 和损失函数定义
- `utils.py` - 工具函数，包含图像加载、保存、批量处理等功能
- `requirements.txt` - 依赖包列表

## ⚙️ 参数调整

### style_transfer_optimized.py

```python
result = st.transfer(
    'content.jpg',
    'style.jpg', 
    steps=300,              # 优化步数，更多步数=更好质量但更慢
    style_weight=1e5,       # 风格权重，更高=更明显的风格
    content_weight=1        # 内容权重，更高=保留更多内容细节
)
```

### style_transfer.py

```python
result = style_transfer.transfer(
    content_path='content.jpg',
    style_path='style.jpg',
    num_steps=300,
    style_weight=100000,
    content_weight=1,
    optimizer='LBFGS'  # 'LBFGS' 或 'Adam'
)
```

## 🎨 使用技巧

### 参数调优建议：

1. **增加风格效果**: 提高 `style_weight` 到 `1e6`
2. **保留更多内容**: 提高 `content_weight` 到 `10`
3. **更快处理**: 减少步数到 `100-200`
4. **更高质量**: 增加步数到 `500-1000`

### 图像选择建议：

- **内容图像**: 选择主体清晰、构图简洁的图像
- **风格图像**: 选择纹理丰富、风格明显的艺术作品

## 🔧 高级功能

### 支持的优化器（仅 style_transfer.py）：
- **LBFGS** (默认): 质量更高，收敛更快
- **Adam**: 更稳定，适合调试

### 预设配置：

| 效果 | 风格权重 | 内容权重 | 步数 | 说明 |
|------|----------|----------|------|------|
| 轻微风格 | 1e4 | 10 | 200 | 保留原貌，少量风格 |
| 平衡 | 1e5 | 1 | 300 | 推荐，平衡效果 |
| 强风格 | 1e6 | 0.1 | 400 | 风格突出 |
| 艺术化 | 1e7 | 0.01 | 500 | 极强艺术效果 |

> 注：上述预设适用于 `style_transfer_optimized.py`，`style_transfer.py` 的权重参数格式相同。

## 📊 性能优化

- **GPU加速**: 自动检测并使用CUDA
- **内存优化**: 512x512分辨率平衡质量和内存
- **批处理**: 使用utils.py中的`batch_style_transfer`函数进行多图处理

## 🐛 故障排除

### 常见问题：

1. **CUDA内存不足**: 减小图像尺寸或使用CPU
2. **风格损失为0**: 检查图像路径是否正确
3. **效果不明显**: 增加style_weight
4. **内容丢失**: 增加content_weight

### 系统要求：
- Python 3.7+
- PyTorch 1.9+
- 4GB+ GPU内存（推荐）
- 8GB+ RAM

## 📈 示例结果

运行后将生成：
- `output.jpg` - 主要输出文件
- 控制台显示优化过程
- 自动显示对比图

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- Gatys, L. A., et al. "A Neural Algorithm of Artistic Style"
- PyTorch官方教程
- 开源社区的贡献