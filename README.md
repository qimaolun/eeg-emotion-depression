# EEG 情绪/抑郁分类

第十届全国大学生生物医学工程创新设计竞赛 - 作品ID 3215

## 项目概述

基于30通道EEG脑电信号，分类抑郁患者的情绪状态（中性 vs 积极）。

- **数据**: 48被试 (训练集)，每被试50s中性+50s积极EEG
- **采样率**: 250Hz，30通道
- **评估**: 5-Fold GroupKFold (按被试划分)，5个随机种子

## 通道信息

数据集使用30通道EEG（非标准命名，已映射到MNE标准10-20系统）:

```
FP1 FP2 F7 F3 FZ F4 F8 FT7 FC3 FCZ FC4 FT8
T3 C3 CZ C4 T4 TP7 CP3 CPZ CP4 TP8
T5 P3 PZ P4 T6 O1 OZ O2
```

19通道子集 (用于braindecode模型):
```
FP1 FP2 F7 F3 FZ F4 F8 T3 C3 CZ C4 T4 T5 P3 PZ P4 T6 O1 O2
```

## 实验结果

### 1. 自定义深度学习模型

| 模型 | 30ch准确率 | 19ch准确率 | 参数量 |
|------|-----------|-----------|--------|
| **EEGNetLite** | **0.6732±0.0039** | **0.6731±0.0030** | ~30K |
| BD_FBCNet | 0.6785±0.0029 | 0.6674±0.0045 | - |
| ResNet1D | 0.6568±0.0038 | 0.6561±0.0048 | ~100K |
| TemporalAttn | 0.6520±0.0024 | 0.6517±0.0054 | ~50K |
| MultiScaleCNN | 0.6445±0.0029 | 0.6470±0.0021 | ~30K |
| DualPath | 0.6377±0.0013 | 0.6419±0.0022 | ~30K |
| FreqAttn | 0.6214±0.0025 | 0.6260±0.0052 | ~30K |
| EEGDINO (adapter) | 0.5559±0.0033 | 0.5578±0.0060 | ~6M |
| LaBraM (adapter) | 0.5560±0.0022 | 0.5514±0.0045 | ~6M |

### 2. Braindecode 预训练模型

| 模型 | 30ch准确率 | 19ch准确率 |
|------|-----------|-----------|
| BD_FBCNet | **0.6785±0.0029** | 0.6674±0.0045 |
| BD_ATCNet | 0.6578±0.0046 | 0.6470±0.0040 |
| BD_SCCNet | 0.6547±0.0049 | 0.6536±0.0057 |
| BD_EEGNet | 0.6514±0.0073 | 0.6405±0.0046 |

### 3. 传统机器学习

| 模型 | 准确率 |
|------|--------|
| **LightGBM (Optuna调优)** | **0.7507** |
| 手工特征: 频带功率 + 不对称性 + 统计特征 + Hjorth参数 |

### 4. 数据增强

| 模型 | 基线 | 增强后 | 提升 |
|------|------|--------|------|
| EEGNetLite_30ch | 0.6732 | **0.6849±0.0022** | +1.2% |

增强方法: 高斯噪声 + 时间平移 + 随机缩放 + 通道dropout

### 5. 集成学习

| 方法 | 准确率 |
|------|--------|
| **Top-3 软投票** (FBCNet+EEGNetLite+ResNet1D) | **0.6843±0.0010** |

### 6. 新模型架构

| 模型 | 准确率 |
|------|--------|
| ChannelAttnNet | 0.6633±0.0023 |
| InceptionEEG | 0.6621±0.0036 |
| SpatialTemporalAttn | 0.6548±0.0032 |
| EEGConformer | 0.6475±0.0034 |

### 7. Interpolated 预训练模型

| 模型 | 状态 | 备注 |
|------|------|------|
| InterpLaBraM | 🔄 训练中 | bs=4 + 梯度累积 |
| InterpBIOT | 0.6341±0.0043 | ✅ 完成 |
| InterpBENDR | 0.5000 | 未收敛 |
| InterpLaBraM (OOM) | - | backward需15.31GiB |

### 8. Optuna深度调优

| 模型 | 状态 | 最佳值 |
|------|------|--------|
| EEGNetLiteV2 | 🔄 搜索中 (100 trials) | 进行中 |

## 最佳结果汇总

| 排名 | 方法 | 准确率 | 类型 |
|------|------|--------|------|
| 🥇 | LightGBM + 手工特征 | **0.7507** | 传统ML |
| 🥈 | 集成Top-3 软投票 | **0.6843** | DL集成 |
| 🥉 | EEGNetLite + 数据增强 | **0.6849** | DL+增强 |
| 4 | BD_FBCNet_30ch | 0.6785 | 预训练 |
| 5 | EEGNetLite_30ch | 0.6732 | 自定义DL |

## 项目结构

```
eeg_emotion/
├── README.md                    # 本文件
├── experiments/
│   ├── run_gpu.py              # 主实验脚本 (GPU0: TaskA / GPU1: TaskB)
│   ├── exp1_full_eval.py       # 完整评估脚本
│   ├── phase_remaining_gpu0.py # 集成/新架构/Optuna
│   └── interp_labram_dual_gpu.py # InterpLaBraM双卡实验
├── results/
│   ├── gpu0_taskA_results.json # 30ch模型结果
│   ├── gpu1_taskB_results.json # 19ch模型结果
│   ├── augmentation_results.json # 数据增强结果
│   ├── interp_labram_results.json # 预训练模型结果
│   └── X_interp_128ch.npy      # 预插值数据 (30ch→128ch)
├── scripts/
│   └── score_predictions.py    # 评分脚本
└── docs/
    └── ...                     # 文档
```

## 使用方法

### 环境要求

```bash
pip install torch braindecode mne lightgbm optuna h5py scikit-learn
```

### 运行实验

```bash
# GPU0: 自定义模型 + braindecode 30ch
CUDA_VISIBLE_DEVICES=0 python3 experiments/run_gpu.py 0 A

# GPU1: 19ch + Interpolated + ML
CUDA_VISIBLE_DEVICES=1 python3 experiments/run_gpu.py 1 B

# 集成学习 + 新架构 + Optuna
python3 experiments/phase_remaining_gpu0.py

# InterpLaBraM (需要预插值数据)
CUDA_VISIBLE_DEVICES=1 python3 experiments/interp_labram_dual_gpu.py
```

### 数据预处理

数据位于 `emotion-data-depression/Train/{Normal,Patient}/*.mat`

每个.mat文件包含:
- `EEG_data_neu`: 中性状态EEG (n_samples, 30, 250)
- `EEG_data_pos`: 积极状态EEG (n_samples, 30, 250)

## 技术要点

1. **通道映射**: 非标准30通道 → MNE standard_1005 系统
2. **预训练模型插值**: 30ch → 128ch (LaBraM标准通道) 通过spline插值
3. **内存优化**: InterpLaBraM backward需15.31GiB，使用bs=4+梯度累积解决
4. **CUDA内存碎片**: 使用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

## 竞赛信息

- **竞赛**: 第十届全国大学生生物医学工程创新设计竞赛
- **作品ID**: 3215
- **类别**: 情绪/抑郁分类
