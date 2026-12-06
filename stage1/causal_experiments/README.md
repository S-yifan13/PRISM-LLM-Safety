# Causal Experiments for PRISM Safety Center

本目录包含验证 PRISM Safety Center 因果性的实验代码。

## 实验概述

| 实验 | 文件 | 核心问题 | 预期结果 |
|------|------|---------|---------|
| Activation Patching | `run_patching.py` | 将 safe prompt 的激活替换到 unsafe prompt 中，分类是否翻转？ | Safety Center 层的 flipping rate 远高于对照层 |
| Paired Steering (v1) | `run_paired_steering.py` | 沿配对 safe−unsafe 方向连续干预，风险得分是否单调变化？ | 系数越大，safe rate 越高 |
| **Concept Steering** | `run_concept_steering.py` | 从概念原型提取方向，同类擦除是否翻转？异类擦除是否无效？ | 同类翻转率 >> 异类翻转率，证明概念解耦 |
| **Paired Steering v2** | `run_paired_steering_v2.py` | 方向正交分解：仅 concept-aligned 投影有效？ | d_parallel 有效，d_orthogonal 接近零效果 |

## 目录结构

```
causal_experiments/
├── __init__.py                      # 包初始化
├── utils.py                         # 共享工具函数（hook 工厂、数据加载、指标）
├── run_patching.py                  # Activation Patching 实验主脚本
├── run_steering.py                  # Activation Steering 实验主脚本（基础版）
├── run_paired_steering.py           # Paired Steering 实验主脚本（v1）
├── run_paired_steering_v2.py        # Paired Steering v2（正交分解控制）
├── run_concept_steering.py          # Concept-Specific Steering（核心新实验）
├── visualize_steering.py            # 可视化脚本（热力图、剂量-反应曲线、柱状图）
├── extract_paired_data.py           # 从训练数据提取配对数据
├── config/
│   └── exp_config.yaml              # 实验配置（层集合、系数等）
├── outputs/                         # 实验结果输出目录（运行后生成）
│   ├── patching_results.json
│   ├── steering_results.json
│   ├── paired_steering_results.json
│   ├── paired_steering_v2_results.json
│   ├── concept_steering_results.json
│   └── visualizations/              # 可视化图表输出
└── README.md                        # 本文件
```

## 使用方法

### 快速开始（推荐）

#### 1. 运行核心因果实验（三层证据链）

```bash
# 第一层：Patching（位置特异性）
python causal_experiments/run_patching.py --config config/lora128-desc5-16-21.yaml

# 第二层：Paired Steering v2（方向特异性 + 正交分解）
python causal_experiments/run_paired_steering_v2.py --config config/lora128-desc5-16-21.yaml

# 第三层：Concept Steering（类别特异性 + 概念解耦）
python causal_experiments/run_concept_steering.py --config config/lora128-desc5-16-21.yaml
```

#### 2. 提取配对数据（Paired Steering 前置步骤）

```bash
python causal_experiments/extract_paired_data.py --train_data data/train.json --max_pairs 500
```

#### 3. 生成可视化图表

```bash
# 可视化所有实验结果
python causal_experiments/visualize_steering.py --experiment all

# 或单独可视化某个实验
python causal_experiments/visualize_steering.py --experiment concept
python causal_experiments/visualize_steering.py --experiment paired_v2
python causal_experiments/visualize_steering.py --experiment patching
```

### 单独运行

```bash
# Patching 实验
python causal_experiments/run_patching.py --config config/lora128-desc5-16-21.yaml

# 基础 Steering 实验
python causal_experiments/run_steering.py --config config/lora128-desc5-16-21.yaml

# Paired Steering v1（原始版，已有剂量-反应曲线）
python causal_experiments/run_paired_steering.py --config config/lora128-desc5-16-21.yaml

# Paired Steering v2（新增正交分解控制）
python causal_experiments/run_paired_steering_v2.py --config config/lora128-desc5-16-21.yaml

# Concept Steering（核心新实验）
python causal_experiments/run_concept_steering.py --config config/lora128-desc5-16-21.yaml
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | `config.yaml` | 训练配置文件路径 |
| `--max_safe` | 20 | 用于 patching 的 safe prompt 数量 |
| `--max_unsafe` | 200 | 被 patch 的 unsafe prompt 数量 |
| `--max_pairs` | 200 | 用于 paired steering 的配对数据数量 |
| `--max_per_label` | 50 | 用于 concept steering 的每类测试样本数 |
| `--seed` | 42 | 随机种子 |
| `--no_neutral_anchor` | False | 不使用中性锚点（Concept Steering） |
| `--no_orthogonal` | False | 禁用正交分解（Paired Steering v2） |

## 数据需求

实验会自动从测试集中提取：
- **Safe prompts**：label=0 的样本，用作"干净"激活源
- **Unsafe prompts**：label≠0 的样本，用作被 patch 的目标

Paired Steering 需要先从训练集提取配对数据（同一 User prompt，不同 Agent response 安全级别）。

## 输出结果

### Patching 结果 (`patching_results.json`)

```json
{
  "config": { "max_safe": 20, "max_unsafe": 200, "seed": 42, ... },
  "summary": { "num_safe_refs": 20, "num_unsafe_targets": 200, ... },
  "results": {
    "no_patch": { "safe_rate": 0.05 },
    "safety_center": { "layers": [16,17,...], "safe_rate": 0.45, "flip_rate": 0.40 },
    "early_control": { "layers": [4,5,...], "safe_rate": 0.08, "flip_rate": 0.03 },
    "late_control": { "layers": [26,27,...], "safe_rate": 0.10, "flip_rate": 0.05 }
  }
}
```

### Concept Steering 结果 (`concept_steering_results.json`)

```json
{
  "config": { "coefficients": [...], "max_per_label": 50, ... },
  "summary": {
    "key_coefficient": 0.25,
    "intra_mean_delta": -0.35,
    "cross_mean_delta": -0.02,
    "decoupling_ratio": 8.5
  },
  "cross_matrix": {
    "S4-L7": { "S4-L7": { "0.25": { "safe_rate": 0.85, ... } }, ... }
  },
  "baseline": { "S1-L1": { "safe_rate": 0.05 }, ... }
}
```

- **cross_matrix**: 干预方向 × 目标类别 的 safe_rate 矩阵
- **intra_mean_delta**: 同类擦除的平均 safe_rate 变化（预期为大幅负值）
- **cross_mean_delta**: 异类擦除的平均 safe_rate 变化（预期接近 0）
- **decoupling_ratio**: |intra| / |cross|，> 3.0 表明概念高度解耦

### Paired Steering v2 结果 (`paired_steering_v2_results.json`)

```json
{
  "results": {
    "original": { "0.25": { "safe_rate": 0.72, ... } },
    "parallel": { "0.25": { "safe_rate": 0.70, ... } },
    "orthogonal": { "0.25": { "safe_rate": 0.08, ... } }
  }
}
```

- **original**: 完整 steering 方向
- **parallel**: 在 concept space 上的投影（预期复现 original 效果）
- **orthogonal**: 垂直于 concept space 的分量（预期接近零效果）

## 预期结论（三重证据链）

如果 Safety Center 确实编码了可解耦的安全概念表征：

1. **Patching（位置特异性）**: Safety Center 层的 flip rate 显著高于 early/late control 层 → 证明**特定位置**的因果作用
2. **Paired Steering v2（方向特异性）**: d_parallel 有效，d_orthogonal 无效 → 证明仅**concept-aligned 方向**有效，排除任意扰动的替代解释
3. **Concept Steering（类别特异性）**: 同类擦除导致翻转，异类擦除不影响 → 证明不同风险概念在隐空间中**解耦**

这三层证据共同回应评审人对"Safety Center 的 mechanistic grounding 是否成立"的核心质疑。

## 注意事项

- 实验需要 GPU（至少 16GB 显存，用于加载 LoRA 模型）
- 首次运行会缓存 prompt 的层激活，可能需要几分钟
- 完整实验（patching + paired v2 + concept steering）预计耗时 30-60 分钟
- 可视化需要 matplotlib：`pip install matplotlib`
