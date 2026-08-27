# 🎨 PyTorch 神经风格迁移

<p align="center">
  <a href="https://github.com/"><img src="https://img.shields.io/badge/PyTorch-≥1.9-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/"><img src="https://img.shields.io/badge/Python-3.7+-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://github.com/"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
  <a href="https://github.com/"><img src="https://img.shields.io/badge/status-stable-brightgreen" alt="Status"></a>
</p>

高质量的中文神经风格迁移实现，包含两种主流方法：

- **Gatys 等人 (2016)** — 迭代式像素优化，逐张高质量输出（每张 30–120 秒）
- **Johnson 等人 (2016)** — 前馈式快速风格迁移，训练后单次前向推理（GPU 上约 ~10ms）

---

## 📸 效果预览

以 `content.jpg`（校园钟楼）为内容、`style.jpg`（梵高向日葵）为风格，两种方法共用同一组输入：

![内容与风格输入](assets/demo_content_style.jpg)

下面是**两种方法各自真实的风格迁移结果**对比（左：Gatys，右：Johnson）：

![Gatys 与 Johnson 风格迁移结果](assets/demo_result.jpg)

| 方法 | 效果特点 | 耗时 |
|------|----------|------|
| **Gatys 迭代优化** | 更贴近油画的笔触与用色，天空呈蓝绿色、前景偏暖 | ~30–120 秒/张 |
| **Johnson 快速迁移** | 同色调批量输出，色彩偏金黄 | ~10 毫秒/张（GPU） |

---

## 🧭 项目架构

整个代码库分层清晰，从底层工具/模型到上层入口逐级依赖：

```mermaid
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart TD
    subgraph L1["底层 · 工具函数"]
        U["utils.py<br/>gram_matrix · 图像I/O · 批量处理"]
    end

    subgraph L2["模型层"]
        M["style_transfer_model.py<br/>VGGNet · ContentLoss · StyleLoss<br/>Normalization"]
    end

    subgraph L3["入口 · 三种风格迁移"]
        O["style_transfer_optimized.py<br/>Gatys 优化版 ★推荐"]
        S["style_transfer.py<br/>Gatys 完整版 · LBFGS/Adam"]
        F["fast_style_transfer.py<br/>Johnson 前馈 · 训练/推理CLI"]
    end

    U --> M
    M --> O
    M --> S
    M --> F

    style U fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style M fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style O fill:#fef3c7,stroke:#d97706,color:#78350f
    style S fill:#fef3c7,stroke:#d97706,color:#78350f
    style F fill:#fef3c7,stroke:#d97706,color:#78350f
```

### 方法一：Gatys 迭代优化（直接优化像素）

冻结 VGG19，**以像素为可学习参数**，反复最小化内容损失 + 风格损失：

```mermaid
flowchart LR
    A["内容图像"] --> C["VGG19 特征"]
    B["风格图像"] --> G["Gram 矩阵 x5"]
    C --> CL["内容损失 conv4_1"]
    G --> SL["风格损失 x5<br/>权重每层 /4^i"]
    CL --> L["总损失"]
    SL --> L
    L --> OPT{"LBFGS 优化"}
    OPT -->|更新像素| A2["目标图像 = 内容初始化"]
    A2 --> C
    OPT --> OUT["风格化结果"]
    OUT --> SAVE["保存 output_optimized.jpg"]

    style A fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style B fill:#fef3c7,stroke:#d97706,color:#78350f
    style L fill:#fee2e2,stroke:#dc2626,color:#991b1b
```

### 方法二：Johnson 前馈（训练生成器网络）

训练一个 **ImageTransformNet** 生成器，把"输入任何照片 → 输出风格化版本"学成一次前向映射：

```mermaid
flowchart LR
    subgraph TRAIN["训练阶段"]
        D["内容图批量 COCO"] --> G["ImageTransformNet"]
        ST["风格图 1 张"] --> TG["Gram 目标 x5"]
        G --> OUT1["风格化输出"]
        OUT1 --> V["VGG19"]
        V --> CL2["内容损失 conv4_1"]
        V --> SL2["风格损失 x5 + TV 平滑"]
        TG --> SL2
        CL2 --> L2["总损失"]
        SL2 --> L2
        L2 --> ADAM["Adam 更新"]
        ADAM --> G
    end

    subgraph INFER["推理阶段 · 单次前向"]
        PH["新内容图"] --> G2["训练好的生成器"]
        G2 --> OUT2["风格化结果<br/>~10ms"]
    end

    style ST fill:#fef3c7,stroke:#d97706,color:#78350f
    style L2 fill:#fee2e2,stroke:#dc2626,color:#991b1b
    style OUT2 fill:#dcfce7,stroke:#16a34a,color:#14532d
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. Gatys 风格迁移（迭代优化）

适合单张图片的高质量风格化，速度较慢但效果精细。

```bash
# 推荐版本（预计算特征，更快更省内存）
python style_transfer_optimized.py

# 完整功能版（支持 LBFGS/Adam 优化器选择）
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

### 4. 输出对比图 / TensorBoard 日志

```bash
# 带 TensorBoard 日志训练（可选）
python -c "
from style_transfer_optimized import StyleTransferOptimized
st = StyleTransferOptimized()
result = st.transfer('content.jpg', 'style.jpg', log_dir='runs/experiment1')
"
# 然后：tensorboard --logdir runs/experiment1
```

---

## 📁 文件说明

| 文件 | 说明 |
|------|------|
| `style_transfer_optimized.py` | **推荐使用的 Gatys 版本**，预计算特征提升效率，内容损失用 conv4_1 |
| `style_transfer.py` | 完整功能版本，动态插入损失模块，支持 LBFGS 和 Adam 优化器 |
| `style_transfer_model.py` | 模型组件：`VGGNet`（特征提取器）、`ContentLoss`、`StyleLoss`、`Normalization`，以及 `VGG_LAYERS = [0, 5, 10, 19, 28]` |
| `utils.py` | 工具函数：`gram_matrix`、图像 I/O、`batch_style_transfer` 批量处理 |
| `fast_style_transfer.py` | Johnson 快速风格迁移：`ImageTransformNet` 生成器 + 训练/推理 CLI |
| `tests/` | 单元测试：`test_gram.py`、`test_losses.py`、`test_fast_style.py` |

---

## 🎨 两种方法对比

| 特性 | Gatys 迭代优化 | Johnson 快速迁移 |
|------|---------------|-----------------|
| 原理 | 直接优化像素 | 训练生成器网络 |
| 推理速度 | 30–120 秒/张 | **~10 毫秒/张** |
| 训练时间 | 无需训练 | 每风格 1–2 小时 |
| 适用场景 | 单张高质量输出 | 批量处理 / 实时应用 |
| 每风格需训练 | 否 | 是 |
| 质量 | 更高 | 接近（Gram 归一化后） |

### 深度学习要义（来自 `training_explanation.md`）

> **为什么训练快速风格迁移需要大量普通照片（COCO），而不是大量该风格的画？**
> 因为模型学的是"如何把任何一张照片改造为该风格"这个**翻译动作**，而不是学"每个风格画了什么"。

---

## 📄 许可证

MIT License

## 🙏 致谢

- Gatys, L. A., et al. *"A Neural Algorithm of Artistic Style"* (2016)
- Johnson, J., et al. *"Perceptual Losses for Real-Time Style Transfer and Super-Resolution"* (2016)
- PyTorch 官方教程
- COCO 数据集 (https://cocodataset.org)
