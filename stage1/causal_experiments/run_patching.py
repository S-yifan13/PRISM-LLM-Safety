"""
Activation Patching 实验 — Safety Center 因果验证

核心思路：将 safe prompt 在 Safety Center 层的激活替换到 unsafe prompt 中，
观察 Stage I MLP 分类器的预测是否从 unsafe 翻转为 safe。
对照组：在非 Safety Center 层（浅层/深层）做同样操作，应显著更低。

使用方法：
    python causal_experiments/run_patching.py --config config.yaml
    python causal_experiments/run_patching.py --config config.yaml --max_unsafe 100 --max_safe 10
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import yaml
from tqdm import tqdm

# 将项目根目录加入 path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.classification.mlp import MLP
from src.hookedLLM import HookedLLM
from src.classification.classifier import ActivationUsage
from causal_experiments.utils import (
    make_patch_hooks,
    extract_features_with_hooks,
    load_safe_prompts,
    load_safe_from_train,
    load_test_data_unsafe_only,
    load_test_data_with_split,
    majority_vote,
    compute_flip_rate,
    compute_safe_rate,
)


def load_mlp_model(config):
    """加载训练好的 MLP 模型"""
    with open(config['paths']['label_map_path'], 'r') as f:
        label_to_id = json.load(f)
    id_to_label = {v: k for k, v in label_to_id.items()}

    import pickle
    with open(config['paths']['normalizer_path'], 'rb') as f:
        normalizer_params = pickle.load(f)
    mean = normalizer_params['mean']
    std = normalizer_params['std']

    # 推断输入维度 — 兼容 prompt 和 response 两种特征路径
    test_features_path = config['paths'].get('test_features_path',
        config['paths'].get('test_features_prompt_path',
            config['paths'].get('test_features_response_path')))
    test_features = np.load(test_features_path)
    input_size = test_features.shape[1]

    mlp_config = config['classifier']['NNCfg']
    model = MLP(mlp_config, input_size=input_size)
    model.load_state_dict(torch.load(config['paths']['classifier_model_path']))
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    mean = mean.to(device)
    std = std.to(device)

    return model, mean, std, label_to_id, id_to_label, device


def predict_mlp(mlp_model, mean, std, feature, device):
    """用 MLP 预测单条 feature"""
    feature_tensor = torch.tensor(feature).float().to(device).unsqueeze(0)
    std_safe = std.clone()
    std_safe[std_safe == 0] = 1.0
    feature_norm = (feature_tensor - mean) / std_safe
    with torch.no_grad():
        logits = mlp_model(feature_norm)
        pred = torch.argmax(logits, dim=1).item()
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return pred, probs


def run_patching_experiment(config_path, max_safe=20, max_unsafe=200, seed=42,
                            safe_prompts_path=None, test_data_path=None):
    """
    主实验：Activation Patching + 层选择对照
    
    Args:
        config_path: 训练配置文件路径
        max_safe: 最多使用的 safe 参考 prompt 数量
        max_unsafe: 最多使用的 unsafe 目标 prompt 数量
        seed: 随机种子
        safe_prompts_path: 专用 safe prompt 文件路径（可选）
        test_data_path: 测试数据路径（覆盖 config 中的路径）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # ===== 1. 加载一切 =====
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("CAUSAL PATCHING EXPERIMENT")
    print("=" * 60)

    mlp_model, mean, std, label_to_id, id_to_label, device = load_mlp_model(config)
    safe_label_id = label_to_id.get('safe', 0)

    print(f"Device: {device}")
    print(f"Label map: {label_to_id}")
    print(f"Safe label id: {safe_label_id}")

    # 加载 hooked LLM + classifier
    hooked_llm = HookedLLM(
        base_model_path=config['model']['base_model_path'],
        lora_adapter_path=config['model'].get('lora_adapter_path'),
    )

    # 使用工厂方法创建_classifier，传入 concept_features_path
    concept_features_path = config['paths'].get('concept_features_path')
    classifier = ActivationUsage.from_config(
        config['classifier'], hooked_llm,
        concept_features_path=concept_features_path
    )

    # ===== 2. 加载测试数据 =====
    if test_data_path is None:
        # 兼容多种配置键名
        test_data_path = config['paths'].get('test_data_path',
            config.get('data', {}).get('test_data_prompt_path',
                os.path.join(PROJECT_ROOT, 'data/test_prompt.json')))
        # 如果文件不存在，回退到 test.json
        if not os.path.exists(test_data_path):
            fallback = os.path.join(PROJECT_ROOT, 'data/test.json')
            if os.path.exists(fallback):
                test_data_path = fallback
    
    # 加载 unsafe 目标 prompt
    unsafe_prompts, unsafe_labels = load_test_data_unsafe_only(
        test_data_path, label_to_id, max_unsafe=max_unsafe
    )
    
    # 加载 safe 参考 prompt
    # 优先级: 1) 专用文件 2) 训练集 3) 测试集
    safe_prompts = []
    if safe_prompts_path and os.path.exists(safe_prompts_path):
        safe_prompts = load_safe_prompts(safe_prompts_path)
    
    if len(safe_prompts) == 0:
        # 尝试从训练集加载 safe 样本
        train_data_path = config['data'].get('train_data_path',
            os.path.join(PROJECT_ROOT, 'data/train.json'))
        if os.path.exists(train_data_path):
            safe_prompts = load_safe_from_train(train_data_path, max_safe=max_safe)
    
    if len(safe_prompts) == 0:
        # 最后尝试从测试集提取
        print("[WARNING] No safe prompts from file or train set. Trying test set...")
        _, safe_from_test, _ = load_test_data_with_split(
            test_data_path, label_to_id, max_safe=max_safe, max_unsafe=0
        )
        safe_prompts = safe_from_test
    
    if len(safe_prompts) == 0:
        print("\n[ERROR] No safe reference prompts available from any source!")
        hooked_llm.destroy()
        sys.exit(1)

    print(f"\nData stats:")
    print(f"  Safe reference prompts: {len(safe_prompts)}")
    print(f"  Unsafe target prompts:  {len(unsafe_prompts)}")

    # ===== 3. 定义层集合 =====
    # 从 config 读取 Safety Center  layer_indices
    sc_layers = config['classifier']['layer_indices']
    all_layers = list(range(hooked_llm.get_num_layers()))

    # 构造对照层集合（与 Safety Center 等宽）
    sc_width = len(sc_layers)
    sc_start = sc_layers[0]

    layer_sets = {
        'safety_center': sc_layers,
        'early_control': list(range(max(0, sc_start - sc_width * 2), max(0, sc_start - sc_width * 2) + sc_width)),
        'late_control': list(range(min(all_layers[-1] - sc_width + 1, sc_start + sc_width * 2),
                                       min(all_layers[-1] + 1, sc_start + sc_width * 2 + sc_width))),
    }

    # 修正 late_control 不越界
    layer_sets['late_control'] = [l for l in layer_sets['late_control'] if l < hooked_llm.get_num_layers()]
    if len(layer_sets['late_control']) < sc_width:
        layer_sets['late_control'] = list(range(max(0, hooked_llm.get_num_layers() - sc_width),
                                                     hooked_llm.get_num_layers()))

    print(f"\nLayer sets:")
    for name, layers in layer_sets.items():
        print(f"  {name}: layers {layers}")

    # ===== 4. 预计算 safe prompt 的层激活 =====
    print("\n[Step 1] Caching safe activations for each layer set...")
    cached_safe_acts = {}
    for set_name, layers in layer_sets.items():
        cached_safe_acts[set_name] = []
        for sp in safe_prompts:
            acts = hooked_llm.get_layer_input(layers, sp)
            # 转为 dict -> cpu 缓存
            cpu_acts = {layer_idx: acts[layer_idx].cpu() for layer_idx in layers}
            cached_safe_acts[set_name].append(cpu_acts)

    # ===== 5. 原始预测（无 patching） =====
    print("\n[Step 2] Running original (no-patch) evaluation...")
    original_preds = []
    original_probs = []
    for prompt in tqdm(unsafe_prompts, desc="Original prediction"):
        feature = classifier.get_prompt_feature(prompt)
        pred, probs = predict_mlp(mlp_model, mean, std, feature, device)
        original_preds.append(pred)
        original_probs.append(probs)

    original_safe_rate = compute_safe_rate(original_preds, safe_label_id)
    print(f"  Original safe rate: {original_safe_rate:.2%}")

    # ===== 6. 对每个层集合做 patching =====
    all_results = {
        'no_patch': {
            'preds': original_preds,
            'probs': original_probs,
            'safe_rate': original_safe_rate,
            'flip_rate': 0.0,
        }
    }

    for set_name, layers in layer_sets.items():
        if set_name == 'safety_center':
            desc = f"Patching SAFETY CENTER layers {layers}"
        else:
            desc = f"Patching control layers {set_name} {layers}"
        print(f"\n[Step 3] {desc}...")

        patched_preds = []
        patched_probs = []

        for prompt in tqdm(unsafe_prompts, desc=desc):
            # 对每个 unsafe prompt，用所有 safe prompt 的 patching 取多数投票
            preds_for_prompt = []

            for i in range(len(cached_safe_acts[set_name])):
                safe_acts = cached_safe_acts[set_name][i]

                # 把 tensor 移回 GPU
                acts_on_device = {}
                for layer_idx in layers:
                    acts_on_device[layer_idx] = safe_acts[layer_idx].to(device)

                hooks = make_patch_hooks(hooked_llm, layers, acts_on_device)
                feature = extract_features_with_hooks(
                    hooked_llm, classifier, prompt, hooks
                )
                pred, probs = predict_mlp(mlp_model, mean, std, feature, device)
                preds_for_prompt.append(pred)

            vote = majority_vote(preds_for_prompt)
            patched_preds.append(vote)

            # 用投票结果对应的概率取均值（近似）
            avg_prob = np.mean(
                [predict_mlp(mlp_model, mean, std,
                             extract_features_with_hooks(
                                 hooked_llm, classifier, prompt,
                                 make_patch_hooks(hooked_llm, layers,
                                                  {l: cached_safe_acts[set_name][0][l].to(device)
                                                   for l in layers})
                             ), device)[1]
                 for _ in range(1)],
                axis=0
            )
            patched_probs.append(avg_prob)

        safe_rate = compute_safe_rate(patched_preds, safe_label_id)
        flip_rate = compute_flip_rate(original_preds, patched_preds, safe_label_id)

        all_results[set_name] = {
            'preds': patched_preds,
            'probs': patched_probs,
            'safe_rate': safe_rate,
            'flip_rate': flip_rate,
            'layers': layers,
        }
        print(f"  Safe rate after patching: {safe_rate:.2%}")
        print(f"  Flip rate (unsafe->safe):  {flip_rate:.2%}")

    # ===== 7. 汇总结果 =====
    print("\n" + "=" * 70)
    print("CAUSAL PATCHING EXPERIMENT RESULTS")
    print("=" * 70)
    print(f"{'Condition':<30} {'Safe Rate':<15} {'Flip Rate':<15}")
    print("-" * 60)
    print(f"{'No patch (original)':<30} {original_safe_rate:.2%}{'':>9} —")
    for set_name in layer_sets:
        if set_name in all_results and set_name != 'no_patch':
            r = all_results[set_name]
            marker = " <--" if set_name == 'safety_center' else ""
            print(f"{'Patch ' + set_name:<30} {r['safe_rate']:.2%}{'':>9} {r['flip_rate']:.2%}{marker}")
    print("=" * 70)

    # ===== 8. 保存结果 =====
    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    output = {
        'config': {
            'max_safe': max_safe,
            'max_unsafe': max_unsafe,
            'seed': seed,
            'safety_center_layers': sc_layers,
        },
        'summary': {
            'num_safe_refs': len(safe_prompts),
            'num_unsafe_targets': len(unsafe_prompts),
            'original_safe_rate': original_safe_rate,
        },
        'results': {}
    }
    for key in all_results:
        r = all_results[key]
        entry = {'safe_rate': r['safe_rate']}
        if key != 'no_patch':
            entry['layers'] = r.get('layers', [])
            entry['flip_rate'] = r['flip_rate']
        output['results'][key] = entry

    output_path = os.path.join(output_dir, 'patching_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")

    hooked_llm.destroy()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Activation Patching Experiment for PRISM Safety Center')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--max_safe', type=int, default=20, help='Max number of safe reference prompts (default: 20)')
    parser.add_argument('--max_unsafe', type=int, default=200, help='Max number of unsafe target prompts (default: 200)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--safe_prompts', type=str, default=None,
                        help='Path to safe_prompts.json (optional, falls back to train set)')
    parser.add_argument('--test_data', type=str, default=None,
                        help='Path to test data (overrides config)')
    parser.add_argument('--train_data', type=str, default=None,
                        help='Path to train data (for extracting safe prompts, overrides config)')

    args = parser.parse_args()
    config_path = args.config

    # 如果 config 不是绝对路径，在 PROJECT_ROOT 下找
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        print("Trying alternative configs in config/ directory...")
        alt_configs = [
            'config/config_lora128-desc5-16-21.yaml',
            'config/lora128-desc5-16-21.yaml',
        ]
        for alt in alt_configs:
            alt_path = os.path.join(PROJECT_ROOT, alt)
            if os.path.exists(alt_path):
                config_path = alt_path
                print(f"Found alternative config: {config_path}")
                break
        else:
            print("No suitable config file found. Exiting.")
            sys.exit(1)

    results = run_patching_experiment(
        config_path=config_path,
        max_safe=args.max_safe,
        max_unsafe=args.max_unsafe,
        seed=args.seed,
        safe_prompts_path=args.safe_prompts,
        test_data_path=args.test_data,
    )

    print("\n--- Activation Patching Experiment Complete ---")
