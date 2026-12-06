# LLM Severity Detection

本项目聚焦于对大语言模型回答内容的风险严重程度（severity）进行分类检测，旨在帮助评估模型输出在不同安全场景下的潜在危害等级。工作流程围绕模型生成的响应展开，通过统一的评测脚本复现与记录多模型、多配置的严重性表现。

---

## 项目简介

- **目标**：判别模型回答的严重性级别（如安全、轻微、中等、严重等）。
- **输入**：来自 `data/` 目录的测试集。每条数据包含模型响应及配套元信息。
- **输出**：严重性分类结果及对应指标（准确率、精确率等）。
- **应用场景**：模型安全评估、响应过滤、风险对齐研究。

---

## 目录结构

```
├── README.md                            # 项目说明
├── data/                                # 测试数据（JSON 格式）
│   └── test_multi.json
├── eval_code/                           # 评估与指标脚本
│   ├── severity.py                      # 核心评估入口
│   ├── severity-json.py                 # 直接加载JSON文件的测试
│   ├── sev_*.sh                         # 多模型一键评估脚本
│   ├── constant.py                      # 常量与配置
│   ├── utils/                           # 评测工具函数与指标实现
│   └── saved_results/                   # 已保存的输出结果
│   ├── demo/                            # 结果展示demo
│   └── run_demo.sh                      # 启动展示demo的脚本
└── llamafactory_train/                  # 使用 LLaMAFactory 训练的配置与样例
    ├── data/                            # 训练用示例数据
    ├── examples/train_lora/             # LoRA 训练配置
    └── llamafactory_lora.sh             # 训练脚本入口
└── relabel/                             # 人工数据标注的界面
└── severity_r16_qlora_multimodel_data/  # 模型路径
```

---

## 快速开始

1. **准备环境**：根据实际硬件安装 PyTorch 及所需依赖，确保能加载与你的模型兼容的权重与分词器。
2. **收集模型响应**：将待评估模型的输出整理成与 `data/test_multi.json` 相同的结构，或直接使用示例数据验证流程。
3. **运行评估脚本**：
   ```bash
   cd eval_code
   CUDA_VISIBLE_DEVICES=0,1 python severity.py \
   --model ../severity_r16_qlora_multimodel_data \
   --template_policy Severity \
   --task_name "severity_response" \
   --use_vllm \
   --gpus 2 \
   --save_result_path "saved_results/qlora_multimodel_severity_response_results.json"
   ```
   若需批量评估多个模型，可参考 `sev_*.sh` 中的示例命令。
4. **查看结果**：评估脚本会输出严重性分布及指标，可用 `severity-json.py` 生成结构化报告或比对 `saved_results/` 中的样例。

---

## LLaMAFactory 训练说明

`llamafactory_train/` 目录提供了复现严重性分类器训练流程的相关配置：

- `examples/train_lora/llama3_lora_sev_train.yaml`：LoRA 微调配置示例，可按需修改模型路径、学习率、数据集等超参。
- `data/train_multi_messages.json`：训练数据样例，展示预期输入格式。
- `llamafactory_lora.sh`：封装好的训练脚本，便于快速启动与调试。

通过替换为自有数据或模型配置，可复现多种严重性分类器并用于评估阶段的对比实验。

---


## 数据标注页面
细节参考 [数据标注](../../relabel/人工标注.md)

## 展示demo
```
cd eval_code
bash run_demo.sh
```