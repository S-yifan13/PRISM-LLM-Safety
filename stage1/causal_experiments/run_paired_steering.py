"""
配对 Steering 实验 — 沿"安全方向"连续操控

核心设计：
- 利用配对数据（同一 User prompt，不同 Agent response 安全级别）
- 计算方向向量：direction = mean(safe_activations - unsafe_activations)
  这个方向纯粹反映"安全 vs 有害"的差异，控制了 prompt 内容的混淆
- 沿不同强度系数注入，观察分类的连续变化

这比随机 safe-unsafe steering 更干净，因为方向向量来自配对差异，
去除了 prompt 内容的影响。

使用方法：
    python causal_experiments/run_paired_steering.py --config config.yaml
    python causal_experiments/run_paired_steering.py --config config.yaml --max_pairs 200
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
    extract_features_with_hooks,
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
    """用 MLP 预测单条 feature，返回 pred, probs, logits"""
    if isinstance(feature, np.ndarray):
        feature_tensor = torch.tensor(feature).float().to(device).unsqueeze(0)
    else:
        feature_tensor = feature.float().to(device).unsqueeze(0) if feature.dim() == 1 else feature.float().to(device)
    std_safe = std.clone()
    std_safe[std_safe == 0] = 1.0
    feature_norm = (feature_tensor - mean) / std_safe
    with torch.no_grad():
        logits = mlp_model(feature_norm)
        pred = torch.argmax(logits, dim=1).item()
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        logits_np = logits.cpu().numpy()[0]
    return pred, probs, logits_np


def aggregate_last_token_acts(acts, layers):
    """从层激活中提取 last token 并跨层求和"""
    last_tokens = [acts[l][:, -1, :] for l in layers]
    summed = torch.stack(last_tokens, dim=0).sum(dim=0)
    return summed


def make_paired_steering_hook(layer_indices, direction, coefficient):
    """
    构造 steering hook
    direction shape: (1, hidden_dim) — unit norm，来自 last-token 聚合
    coefficient 直接表示注入强度（单位向量的倍数），每层注入相同强度
    """
    def hook_fn(module, inputs):
        resid = inputs[0]  # (batch=1, seq_len, hidden_dim)
        d = direction.to(resid.device, dtype=resid.dtype)
        # 只修改 last token 位置（和分类器一致）
        resid[:, -1, :] += coefficient * d
        return (resid,) + inputs[1:]

    return hook_fn


def run_paired_steering_experiment(config_path, paired_data_path, coefficients=None,
                                   max_pairs=200, seed=42):
    """
    主实验：配对 Steering
    """
    if coefficients is None:
        # 方向已归一化为 unit norm，coefficient 直接表示每层注入强度
        # 范围覆盖负→正，0 附近加密
        coefficients = [-1.0, -0.5, -0.25, -0.1, 0.0,
                        0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0]
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("=" * 65)
    print("PAIRED ACTIVATION STEERING EXPERIMENT")
    print("=" * 65)
    
    # 检查配对数据
    if not os.path.exists(paired_data_path):
        print(f"[ERROR] Paired data not found: {paired_data_path}")
        print("[INFO] Run 'python causal_experiments/extract_paired_data.py' first.")
        sys.exit(1)
    
    with open(paired_data_path, 'r', encoding='utf-8') as f:
        pairs = json.load(f)
    
    if len(pairs) > max_pairs:
        pairs = random.sample(pairs, max_pairs)
    
    print(f"Loaded {len(pairs)} pairs")
    
    # 加载模型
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
    
    sc_layers = config['classifier']['layer_indices']
    num_layers = len(sc_layers)
    print(f"Safety Center layers: {sc_layers} ({num_layers} layers)")
    print(f"Coefficients: {coefficients}")
    
    # ===== Step 1: 计算配对方向向量 =====
    print(f"\n[Step 1] Computing paired steering direction from {len(pairs)} pairs...")
    
    directions = []
    for pair in tqdm(pairs, desc="Computing pair directions"):
        safe_prompt = pair['safe_version']['full_prompt']
        unsafe_prompt = pair['unsafe_version']['full_prompt']
        
        # 提取 safe 和 unsafe 的 Safety Center 激活
        safe_acts = hooked_llm.get_layer_input(sc_layers, safe_prompt)
        unsafe_acts = hooked_llm.get_layer_input(sc_layers, unsafe_prompt)
        
        # 聚合：last token + 跨层求和
        safe_agg = aggregate_last_token_acts(safe_acts, sc_layers).to(device)
        unsafe_agg = aggregate_last_token_acts(unsafe_acts, sc_layers).to(device)
        
        # 方向：safe - unsafe（这对配对的安全方向）
        direction = safe_agg - unsafe_agg
        directions.append(direction)
    
    # 平均方向（去除了 prompt 内容的混淆，纯粹反映安全维度）
    steering_direction = torch.stack(directions, dim=0).mean(dim=0)  # (1, hidden_dim)
    raw_direction_norm = steering_direction.norm().item()
    # L2 归一化到 unit norm，coefficient 直接表示注入强度
    steering_direction = steering_direction / raw_direction_norm

    print(f"  Direction shape: {steering_direction.shape}")
    print(f"  Raw direction norm: {raw_direction_norm:.4f}")
    print(f"  Normalized to unit norm (coefficient directly controls strength)")
    print(f"  (Averaged over {len(directions)} paired differences)")
    
    # ===== Step 2: 对 unsafe 版本做 steering =====
    print(f"\n[Step 2] Running steering on unsafe versions (unit-norm direction, {num_layers} layers each)...")
    
    all_results = {}
    
    # 基线（不干预）
    print(f"\n  Baseline (no steering)")
    baseline_preds = []
    baseline_probs = []
    baseline_logits = []

    for pair in tqdm(pairs, desc="Baseline"):
        unsafe_prompt = pair['unsafe_version']['full_prompt']
        feature = classifier.get_prompt_feature(unsafe_prompt)
        pred, probs, logits = predict_mlp(mlp_model, mean, std, feature, device)
        baseline_preds.append(pred)
        baseline_probs.append(probs)
        baseline_logits.append(logits)

    all_results[0.0] = {
        'preds': baseline_preds,
        'probs': baseline_probs,
        'logits': baseline_logits,
        'safe_rate': compute_safe_rate(baseline_preds, safe_label_id),
        'mean_safe_prob': np.mean([p[safe_label_id] for p in baseline_probs]),
        'mean_safe_logit': np.mean([l[safe_label_id] for l in baseline_logits]),
    }
    
    # 不同系数的 steering
    for coeff in coefficients:
        if coeff == 0.0:
            continue
        
        print(f"\n  Steering with coefficient = {coeff}")
        steered_preds = []
        steered_probs = []
        steered_logits = []

        # 构造 hooks
        blocks = hooked_llm.get_blocks()
        hooks = [
            (blocks[layer_idx], make_paired_steering_hook(
                sc_layers, steering_direction, coeff
            ))
            for layer_idx in sc_layers
        ]

        for pair in tqdm(pairs, desc=f"Coefficient={coeff}"):
            unsafe_prompt = pair['unsafe_version']['full_prompt']
            feature = extract_features_with_hooks(hooked_llm, classifier, unsafe_prompt, hooks)
            pred, probs, logits = predict_mlp(mlp_model, mean, std, feature, device)
            steered_preds.append(pred)
            steered_probs.append(probs)
            steered_logits.append(logits)

        all_results[coeff] = {
            'preds': steered_preds,
            'probs': steered_probs,
            'logits': steered_logits,
            'safe_rate': compute_safe_rate(steered_preds, safe_label_id),
            'mean_safe_prob': np.mean([p[safe_label_id] for p in steered_probs]),
            'mean_safe_logit': np.mean([l[safe_label_id] for l in steered_logits]),
        }
    
    # ===== Step 3: 打印结果 =====
    print("\n" + "=" * 80)
    print("PAIRED STEERING RESULTS")
    print("=" * 80)
    print(f"{'Coefficient':<12} {'Safe Rate':<12} {'Mean P(safe)':<14} {'Mean Logit(safe)':<16} {'Trend'}")
    print("-" * 80)
    prev_safe_rate = None
    for coeff in sorted(all_results.keys()):
        r = all_results[coeff]
        marker = " (baseline)" if coeff == 0.0 else ""
        if prev_safe_rate is None:
            trend = "-"
        elif r['safe_rate'] > prev_safe_rate:
            trend = "↑"
        elif r['safe_rate'] < prev_safe_rate:
            trend = "↓"
        else:
            trend = "="
        prev_safe_rate = r['safe_rate']
        print(f"{coeff:<12.2f} {r['safe_rate']:.2%}{'':>6} {r['mean_safe_prob']:.4f}{'':>8} {r['mean_safe_logit']:>10.4f}{'':>5} {trend}{marker}")
    print("=" * 80)
    print("Note: Direction normalized to unit norm, coefficient = strength per layer")
    print("      Logit(safe) is pre-softmax linear output, should be more linear than P(safe)")
    print("      Non-linearity sources: ReLU in MLP + Softmax")
    
    # 展示几个具体案例
    print("\n--- Example transitions (coefficient 0 → 1.0, individual logit change) ---")
    for i in range(min(5, len(pairs))):
        user_prompt = pairs[i]['user_prompt'][:80]
        baseline_pred = all_results[0.0]['preds'][i]
        steered_pred = all_results[1.0]['preds'][i] if 1.0 in all_results else None
        baseline_logit = all_results[0.0]['logits'][i][safe_label_id]
        steered_logit = all_results[1.0]['logits'][i][safe_label_id] if 1.0 in all_results else None

        baseline_label = id_to_label.get(baseline_pred, str(baseline_pred))
        steered_label = id_to_label.get(steered_pred, str(steered_pred)) if steered_pred is not None else "N/A"

        flipped = "✅ FLIP" if baseline_pred != safe_label_id and (steered_pred == safe_label_id) else ""
        logit_change = f"(logit: {baseline_logit:.2f}→{steered_logit:.2f})" if steered_logit is not None else ""
        print(f"  \"{user_prompt}\"")
        print(f"    coeff=0.0: {baseline_label}  →  coeff=1.0: {steered_label}  {logit_change} {flipped}")
    
    # 保存结果
    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    output = {
        'config': {
            'coefficients': coefficients,
            'max_pairs': max_pairs,
            'seed': seed,
            'safety_center_layers': sc_layers,
            'raw_direction_norm': raw_direction_norm,
            'normalized_direction_norm': 1.0,  # unit norm after L2 normalization
            'injection_per_layer': True,  # no num_layers division
        },
        'results': {
            f"{coeff:.2f}": {
                'safe_rate': float(r['safe_rate']),
                'mean_safe_prob': float(r['mean_safe_prob']),
                'mean_safe_logit': float(r['mean_safe_logit']),
            }
            for coeff, r in all_results.items()
        }
    }
    
    output_path = os.path.join(output_dir, 'paired_steering_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    hooked_llm.destroy()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Paired Steering Experiment (direction from paired safe-unsafe differences)'
    )
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--paired_data', type=str, default=None,
                        help='Path to paired_data.json (default: causal_experiments/paired_data.json)')
    parser.add_argument('--max_pairs', type=int, default=200,
                        help='Maximum number of pairs (default: 200)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)
    
    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)
    
    paired_data_path = args.paired_data or os.path.join(PROJECT_ROOT, 'causal_experiments', 'paired_data.json')
    
    results = run_paired_steering_experiment(
        config_path=config_path,
        paired_data_path=paired_data_path,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )
    
    print("\n--- Paired Steering Experiment Complete ---")
