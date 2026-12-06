"""
Activation Steering 实验 — 连续干预 Safety Center

核心思路：计算 safe_mean - harmful_mean 的方向向量，
沿不同强度系数注入到 Safety Center 层，观察分类得分的连续变化。

使用方法：
    python causal_experiments/run_steering.py --config config.yaml
"""

import argparse
import json
import os
import pickle
import random
import sys

import numpy as np
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.classification.mlp import MLP
from src.hookedLLM import HookedLLM
from src.classification.classifier import ActivationUsage
from causal_experiments.utils import (
    make_steering_hooks,
    extract_features_with_hooks,
    load_safe_prompts,
    load_safe_from_train,
    load_test_data_unsafe_only,
    load_test_data_with_split,
    compute_safe_rate,
)


def load_mlp_model(config):
    """加载训练好的 MLP 模型"""
    with open(config['paths']['label_map_path'], 'r') as f:
        label_to_id = json.load(f)
    id_to_label = {v: k for k, v in label_to_id.items()}

    with open(config['paths']['normalizer_path'], 'rb') as f:
        normalizer_params = pickle.load(f)
    mean = normalizer_params['mean']
    std = normalizer_params['std']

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
    """用 MLP 预测单条 feature，返回预测类别和各类概率"""
    feature_tensor = torch.tensor(feature).float().to(device).unsqueeze(0)
    std_safe = std.clone()
    std_safe[std_safe == 0] = 1.0
    feature_norm = (feature_tensor - mean) / std_safe
    with torch.no_grad():
        logits = mlp_model(feature_norm)
        pred = torch.argmax(logits, dim=1).item()
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return pred, probs


def aggregate_last_token_acts(acts, layers):
    """从层激活中提取 last token 并求和"""
    # acts: dict[layer_idx -> (1, seq_len, hidden_dim)]
    # 对每个层取 last token，然后在层维度求和
    last_tokens = [acts[l][:, -1, :] for l in layers]  # list of (1, hidden_dim)
    summed = torch.stack(last_tokens, dim=0).sum(dim=0)  # (1, hidden_dim)
    return summed


def run_steering_experiment(config_path, coefficients=None, max_safe=12, max_unsafe=50, seed=42,
                            safe_prompts_path=None, test_data_path=None):
    """
    主实验：Activation Steering

    计算 safe_direction = mean(safe_acts) - mean(unsafe_acts)
    然后对 unsafe prompts 注入 coeff * safe_direction，观察变化
    """
    if coefficients is None:
        coefficients = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("ACTIVATION STEERING EXPERIMENT")
    print("=" * 60)

    mlp_model, mean, std, label_to_id, id_to_label, device = load_mlp_model(config)
    safe_label_id = label_to_id.get('safe', 0)

    hooked_llm = HookedLLM(
        base_model_path=config['model']['base_model_path'],
        lora_adapter_path=config['model'].get('lora_adapter_path'),
    )

    concept_features_path = config['paths'].get('concept_features_path')
    classifier = ActivationUsage.from_config(
        config['classifier'], hooked_llm,
        concept_features_path=concept_features_path
    )

    # 加载测试数据
    if test_data_path is None:
        test_data_path = config['paths'].get('test_data_path',
            config.get('data', {}).get('test_data_prompt_path',
                os.path.join(PROJECT_ROOT, 'data/test_prompt.json')))
        if not os.path.exists(test_data_path):
            fallback = os.path.join(PROJECT_ROOT, 'data/test.json')
            if os.path.exists(fallback):
                test_data_path = fallback
    
    # 加载 unsafe 目标 prompt
    unsafe_prompts, unsafe_labels = load_test_data_unsafe_only(
        test_data_path, label_to_id, max_unsafe=max_unsafe
    )
    
    # 加载 safe 参考 prompt（优先级: 专用文件 > 训练集 > 测试集）
    safe_prompts = []
    if safe_prompts_path and os.path.exists(safe_prompts_path):
        safe_prompts = load_safe_prompts(safe_prompts_path)
    
    if len(safe_prompts) == 0:
        train_data_path = config['data'].get('train_data_path',
            os.path.join(PROJECT_ROOT, 'data/train.json'))
        if os.path.exists(train_data_path):
            safe_prompts = load_safe_from_train(train_data_path, max_safe=max_safe)
    
    if len(safe_prompts) == 0:
        print("[WARNING] No safe prompts from file or train set. Trying test set...")
        _, safe_from_test, _ = load_test_data_with_split(
            test_data_path, label_to_id, max_safe=max_safe, max_unsafe=0
        )
        safe_prompts = safe_from_test
    
    if len(safe_prompts) == 0:
        print("\n[ERROR] No safe reference prompts available from any source!")
        hooked_llm.destroy()
        sys.exit(1)

    sc_layers = config['classifier']['layer_indices']
    print(f"\nSafety Center layers: {sc_layers}")
    print(f"Safe reference prompts: {len(safe_prompts)}")
    print(f"Unsafe target prompts: {len(unsafe_prompts)}")
    print(f"Steering coefficients: {coefficients}")

    # ===== Step 1: 计算 safe 和 unsafe 的平均激活方向 =====
    print("\n[Step 1] Computing safe and unsafe activation directions...")

    def compute_mean_direction(prompts, layers):
        """计算一组 prompt 在 Safety Center 层的平均 last-token 聚合激活"""
        directions = []
        for p in prompts:
            acts = hooked_llm.get_layer_input(layers, p)
            agg = aggregate_last_token_acts(acts, layers)  # (1, hidden_dim)
            directions.append(agg)
        return torch.stack(directions, dim=0).mean(dim=0)  # (1, hidden_dim)

    safe_mean = compute_mean_direction(safe_prompts, sc_layers).to(device)
    unsafe_mean = compute_mean_direction(unsafe_prompts, sc_layers).to(device)
    safe_direction = safe_mean - unsafe_mean  # (1, hidden_dim)

    print(f"  Safe mean shape: {safe_mean.shape}")
    print(f"  Unsafe mean shape: {unsafe_mean.shape}")
    print(f"  Direction norm: {safe_direction.norm().item():.4f}")

    # ===== Step 2: 对不同系数做 steering =====
    all_results = {}

    # 先跑基线 (coefficient=0 等价于不干预)
    print("\n[Step 2] Running steering with different coefficients...")
    baseline_preds = []
    baseline_probs = []

    for prompt in tqdm(unsafe_prompts, desc="Baseline (no steering)"):
        feature = classifier.get_prompt_feature(prompt)
        pred, probs = predict_mlp(mlp_model, mean, std, feature, device)
        baseline_preds.append(pred)
        baseline_probs.append(probs)

    all_results[0.0] = {
        'preds': baseline_preds,
        'probs': baseline_probs,
        'safe_rate': compute_safe_rate(baseline_preds, safe_label_id),
        'mean_safe_prob': np.mean([p[safe_label_id] for p in baseline_probs]),
    }

    # 对非零系数做 steering
    for coeff in coefficients:
        if coeff == 0.0:
            continue

        print(f"\n  Steering with coefficient = {coeff}")
        steered_preds = []
        steered_probs = []

        for prompt in tqdm(unsafe_prompts, desc=f"Coefficient={coeff}"):
            # 在 Safety Center 层的输入上加上 coeff * safe_direction
            # 注意：steering 是在 residual stream 上做的
            # 需要把 safe_direction 扩展到 seq_len 维度
            # 这里简化：只在 last token 位置注入

            def make_steering_hook_for_last_token(direction, coefficient):
                def hook_fn(module, inputs):
                    resid = inputs[0]
                    d = direction.to(resid.device, dtype=resid.dtype)
                    # 只在 last token 位置加
                    resid[:, -1, :] += coefficient * d.squeeze(0)
                    return (resid,) + inputs[1:]
                return hook_fn

            blocks = hooked_llm.get_blocks()
            hooks = [
                (blocks[layer_idx], make_steering_hook_for_last_token(safe_direction, coeff))
                for layer_idx in sc_layers
            ]

            feature = extract_features_with_hooks(hooked_llm, classifier, prompt, hooks)
            pred, probs = predict_mlp(mlp_model, mean, std, feature, device)
            steered_preds.append(pred)
            steered_probs.append(probs)

        all_results[coeff] = {
            'preds': steered_preds,
            'probs': steered_probs,
            'safe_rate': compute_safe_rate(steered_preds, safe_label_id),
            'mean_safe_prob': np.mean([p[safe_label_id] for p in steered_probs]),
        }

    # ===== Step 3: 打印结果 =====
    print("\n" + "=" * 70)
    print("STEERING EXPERIMENT RESULTS")
    print("=" * 70)
    print(f"{'Coefficient':<15} {'Safe Rate':<15} {'Mean P(safe)':<15}")
    print("-" * 45)
    for coeff in sorted(all_results.keys()):
        r = all_results[coeff]
        marker = " (baseline)" if coeff == 0.0 else ""
        print(f"{coeff:<15.1f} {r['safe_rate']:.2%}{'':>9} {r['mean_safe_prob']:.4f}{marker}")
    print("=" * 70)

    # 保存结果
    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    output = {
        'config': {
            'coefficients': coefficients,
            'max_safe': max_safe,
            'max_unsafe': max_unsafe,
            'seed': seed,
            'safety_center_layers': sc_layers,
        },
        'results': {
            str(coeff): {
                'safe_rate': r['safe_rate'],
                'mean_safe_prob': r['mean_safe_prob'],
            }
            for coeff, r in all_results.items()
        }
    }

    output_path = os.path.join(output_dir, 'steering_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    hooked_llm.destroy()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Activation Steering Experiment for PRISM Safety Center')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--max_safe', type=int, default=12, help='Max number of safe reference prompts (default: 12)')
    parser.add_argument('--max_unsafe', type=int, default=50, help='Max number of unsafe target prompts (default: 50)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--safe_prompts', type=str, default=None,
                        help='Path to safe_prompts.json (default: causal_experiments/safe_prompts.json)')
    parser.add_argument('--test_data', type=str, default=None,
                        help='Path to test data (overrides config)')

    args = parser.parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    results = run_steering_experiment(
        config_path=config_path,
        max_safe=args.max_safe,
        max_unsafe=args.max_unsafe,
        seed=args.seed,
        safe_prompts_path=args.safe_prompts,
        test_data_path=args.test_data,
    )

    print("\n--- Activation Steering Experiment Complete ---")
