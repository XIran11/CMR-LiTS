# CMR-LiTS

CMR-LiTS 是面向多尺度肝脏肿瘤分割的因果启发框架，结合文本引导的反事实学习、Lorentz 层级语义学习与候选病灶证据决策。

本项目为 LiTS、WAW-TACE、CRLM 和 HCC-TACE-Seg 提供统一实现。各数据集共用模型、损失函数及训练与推理流程，通过数据清单指定输入，并分别训练模型。

代码包含模型、训练目标，以及统一的数据读取、训练和 CT 推理入口。

## 方法概述

- **两阶段分割**：先定位肝脏区域，再通过残差三维 U-Net 预测肿瘤。
- **文本引导的反事实学习（TCL）**：沿肿瘤相关语义方向构建特征干预，结合视觉对齐、HSIC、原型对比和尺度监督。
- **Lorentz 层级语义学习（LHSL）**：联合建模肿瘤存在性、单发或多发属性及病灶尺寸，连接局部图像块与病例级信息。
- **病灶感知采样**：组合病灶中心、边界、偏移和肝内背景视图，增加小病灶及多发病灶的训练机会。
- **候选病灶证据决策（ECD）**：融合分割置信度、层级语义一致性和干预响应，生成最终分割结果。

## 环境与安装

需要 Python 3.10 或更高版本、PyTorch 2.4 或更高版本。请根据运行环境安装适配的 PyTorch，然后在项目根目录执行：

```bash
python -m pip install -e .
python -m cmr_lits --help
```

运行依赖为 PyTorch、NumPy、SciPy、nibabel 和 OpenCLIP。

## 数据准备

训练与 ECD 拟合输入为三维 NIfTI 格式 CT 与对应分割标签，CT 强度保留 HU 值。分割标签使用下表中的编码。

| 标签值 | 含义 |
| --- | --- |
| 0 | 背景 |
| 1 | 肝脏 |
| 2 | 肿瘤 |

图像与标签应具有一致的物理坐标，并使用匹配期相的标注。同一患者的多次扫描或多期影像必须使用相同的患者标识，保持患者级划分隔离。

病例信息表采用 CSV 格式，包含以下字段：

| 字段 | 含义 |
| --- | --- |
| `case_id` | 病例或扫描标识 |
| `patient_id` | 患者标识 |
| `image` | CT 图像路径 |
| `label` | 分割标签路径 |
| `split` | 患者级划分，指定 `train`、`val` 或 `test` |

以下命令中的变量需设置为相应的输入或输出路径：

```bash
MANIFEST="<病例 CSV 清单路径>"
TEXT_CACHE="<文本编码缓存路径>"
RUN_DIR="<实验输出目录>"
```

采用数据集已有的患者级划分，或预先按患者确定 7:1:2 的划分。程序读取 CSV 时检查患者隔离。网络训练使用 `train` 行，ECD 拟合使用 `val` 行。可用 `test` 行记录留出病例，这些行的图像与标签路径可以留空。分开的肝脏与肿瘤标注需提前合并为统一标签编码。

## 训练与校准

首先使用冻结的 CLIP ViT-B/16 编码固定提示词，然后依次训练肝脏定位与肿瘤分割模型：

```bash
python -m cmr_lits text --output "$TEXT_CACHE"
python -m cmr_lits train --manifest "$MANIFEST" \
  --run "$RUN_DIR" --stage liver --device cuda
python -m cmr_lits train --manifest "$MANIFEST" \
  --run "$RUN_DIR" --stage tumor --text "$TEXT_CACHE" --device cuda
```

默认每个训练袋包含同一病例的四个 64 × 128 × 128 图像块，每批次包含三个训练袋。每个阶段结束时保存最终 checkpoint 和实际训练配置。首次训练时可用 `--config` 指定 JSON 参数。

肿瘤分割采用残差三维 U-Net，编码器通道数为 32、64、128、256，辅助特征维度为 128。默认使用 AdamW，基础学习率为 2e-4，权重衰减为 1e-4，前五轮线性预热后进行余弦衰减，肿瘤训练最多运行 320 轮。

肿瘤训练目标对应正文式 (6)、(13) 和 (14)。体素分割采用原分辨率、一半分辨率和四分之一分辨率的加权 soft Dice。TCL 使用视觉方向对齐、HSIC、Lorentz 原型对比和尺度对齐。LHSL 使用图像块与病例的加权属性监督和干预损失，并在训练早期逐步引入。两个辅助分支监督编码器，分割解码器使用原始瓶颈特征。

模型训练完成后，在固定网络权重的情况下拟合 ECD 的证据融合模型。

```bash
python -m cmr_lits calibrate --manifest "$MANIFEST" \
  --run "$RUN_DIR" --device cuda
```

目标体素间距与尺寸归一化范围默认由训练患者估计。ECD 使用验证病例的一对一候选匹配生成拟合标签，然后对分割、语义与干预分数进行标准化并拟合加权 L2 正则逻辑回归。融合系数和配置中的决策阈值保存至 `decision.json`。可通过运行配置指定阈值。验证候选不足两个类别时，推理使用配置的肿瘤概率阈值。

## 推理

对新 CT 推理时，提供图像路径、实验目录和输出路径。

```bash
INPUT_CT="<待分割 CT 路径>"
OUTPUT_MASK="<预测结果输出路径>"

python -m cmr_lits predict --run "$RUN_DIR" --image "$INPUT_CT" \
  --output "$OUTPUT_MASK" --device cuda
```

输出保留输入图像的原始空间网格和仿射信息，并采用相同的标签编码。ECD 按候选物理包围盒最长边判定尺寸组，小、中、大分别对应小于 30 mm、30–50 mm 和大于 50 mm。

## 数据来源与许可

各数据集由原提供方分发，使用时应遵循其访问和引用要求：

- [LiTS](https://competitions.codalab.org/competitions/17094)
- [WAW-TACE](https://doi.org/10.5281/zenodo.12741586)
- [CRLM](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/)
- [HCC-TACE-Seg](https://www.cancerimagingarchive.net/collection/hcc-tace-seg/)

代码许可尚未确定。
