"""
Paired Steering v2 — 增强版配对 Steering，支持正交分解控制

在现有 run_paired_steering.py 的基础上，新增：
1. 方向正交分解：将 steering 方向 d 分解为：
   - d_parallel: 在 concept vectors 张成空间上的投影（保持 L2 norm 不变）
   - d_orthogonal: 垂直于 concept vectors 的分量（同 norm 控制）
2. 分别用 d_parallel 和 d_orthogonal 做 steering，比较 safe rate 变化
3. 预期 d_parallel 复现主实验效果，d_orthogonal 接近零效果

这排除"任意扰动即可"的替代解释，证明 concept-aligned 方向的专属驱动作用。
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
    """构造 steering hook（与 v1 相同）"""
    def hook_fn(module, inputs):
        resid = inputs[0]
        d = direction.to(resid.device, dtype=resid.dtype)
        resid[:, -1, :] += coefficient * d
        return (resid,) + inputs[1:]
    return hook_fn


def extract_concept_matrix(classifier):
    """
    从分类器中提取 concept vectors 作为矩阵，用于正交分解。
    对 DescInteractionClassifier: 收集所有 description vectors 为矩阵 C (n_concepts * 5, n_dim)
    对 MultiClassInPlaceProductClassifier: 收集 concept_last_tokens 为矩阵 C (n_concepts, n_dim)

    Returns:
        C: (n_concepts_total, n_dim) 张量
        concept_names: list of str，每行对应的 label
    """
    vectors = []
    names = []

    if hasattr(classifier, 'description_vectors'):
        for label, desc_vectors in classifier.description_vectors.items():
            for i, vec in enumerate(desc_vectors):
                vectors.append(vec)
                names.append(f"{label}_desc{i}")
    elif hasattr(classifier, 'concept_last_tokens'):
        for label, vec in classifier.concept_last_tokens.items():
            vectors.append(vec)
            names.append(label)
    else:
        raise ValueError("Unsupported classifier type")

    C = torch.stack(vectors, dim=0)  # (n_concepts_total, n_dim)
    return C, names


def orthogonal_decompose(direction, concept_matrix):
    """
    将方向向量 d 分解为：
        d = d_parallel + d_orthogonal
    其中 d_parallel 是 d 在 concept_matrix 行空间上的投影，
    d_orthogonal 是垂直分量。

    使用最小二乘法：d_parallel = C^T (C C^T)^{-1} C d
    然后对 d_parallel 和 d_orthogonal 分别做 L2 归一化，保持与原方向相同的 norm。

    Args:
        direction: (n_dim,) 或 (1, n_dim)
        concept_matrix: (n_concepts_total, n_dim)

    Returns:
        d_parallel: (n_dim,)，norm 与 direction 相同
        d_orthogonal: (n_dim,)，norm 与 direction 相同
    """
    if direction.dim() == 2:
        direction = direction.squeeze(0)
    direction = direction.to(concept_matrix.device)

    original_norm = direction.norm().item()

    # 投影到 concept 行空间
    # C: (m, n), d: (n,)
    # d_parallel = C^T @ (C @ C^T)^{-1} @ C @ d
    C = concept_matrix.float()
    d = direction.float()

    # C @ C^T: (m, m)
    CCT = C @ C.T
    # 加正则化避免奇异
    CCT_reg = CCT + 1e-5 * torch.eye(CCT.shape[0], device=CCT.device)
    CCT_inv = torch.linalg.inv(CCT_reg)

    # C @ d: (m,)
    Cd = C @ d

    # 系数: (m,)
    coeffs = CCT_inv @ Cd

    # d_parallel: (n,)
    d_parallel = C.T @ coeffs

    # d_orthogonal
    d_orthogonal = d - d_parallel

    # 归一化到原始 norm（保持单位一致，使 coefficient 直接可比）
    if d_parallel.norm() > 1e-8:
        d_parallel = d_parallel / d_parallel.norm() * original_norm
    if d_orthogonal.norm() > 1e-8:
        d_orthogonal = d_orthogonal / d_orthogonal.norm() * original_norm

    return d_parallel, d_orthogonal


def run_paired_steering_v2_experiment(config_path, paired_data_path,
                                       coefficients=None, max_pairs=200,
                                       enable_orthogonal=True, seed=42):
    """
    主实验：Paired Steering v2（支持正交分解控制）
    """
    if coefficients is None:
        coefficients = [-1.0, -0.5, -0.25, -0.1, 0.0,
                        0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 70)
    print("PAIRED STEERING v2 EXPERIMENT (with Orthogonal Decomposition)")
    print("=" * 70)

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

    # 提取 concept matrix（用于正交分解）
    concept_matrix = None
    if enable_orthogonal:
        print("\n[Step 0] Extracting concept matrix for orthogonal decomposition...")
        concept_matrix, concept_names = extract_concept_matrix(classifier)
        print(f"  Concept matrix shape: {concept_matrix.shape}")

    # ===== Step 1: 计算配对方向向量 =====
    print(f"\n[Step 1] Computing paired steering direction from {len(pairs)} pairs...")

    directions = []
    for pair in tqdm(pairs, desc="Computing pair directions"):
        safe_prompt = pair['safe_version']['full_prompt']
        unsafe_prompt = pair['unsafe_version']['full_prompt']

        safe_acts = hooked_llm.get_layer_input(sc_layers, safe_prompt)
        unsafe_acts = hooked_llm.get_layer_input(sc_layers, unsafe_prompt)

        safe_agg = aggregate_last_token_acts(safe_acts, sc_layers).to(device)
        unsafe_agg = aggregate_last_token_acts(unsafe_acts, sc_layers).to(device)

        direction = safe_agg - unsafe_agg
        directions.append(direction)

    steering_direction = torch.stack(directions, dim=0).mean(dim=0)  # (1, hidden_dim)
    raw_direction_norm = steering_direction.norm().item()
    steering_direction = steering_direction / raw_direction_norm

    print(f"  Direction shape: {steering_direction.shape}")
    print(f"  Raw direction norm: {raw_direction_norm:.4f}")
    print(f"  Normalized to unit norm")

    # 正交分解
    d_orig = steering_direction
    d_parallel = None
    d_orthogonal = None

    if enable_orthogonal and concept_matrix is not None:
        print("\n[Step 1b] Orthogonal decomposition...")
        d_parallel, d_orthogonal = orthogonal_decompose(
            steering_direction.squeeze(0), concept_matrix.to(device)
        )
        print(f"  d_parallel norm: {d_parallel.norm().item():.4f}")
        print(f"  d_orthogonal norm: {d_orthogonal.norm().item():.4f}")
        print(f"  d_parallel · d_orthogonal: {torch.dot(d_parallel, d_orthogonal).item():.6f}")
        # 验证正交性：d_parallel + d_orthogonal 应该 ≈ 原始方向（归一化前）
        d_reconstructed = d_parallel + d_orthogonal
        d_reconstructed_norm = d_reconstructed.norm().item()
        print(f"  Reconstructed norm: {d_reconstructed_norm:.4f} (should ≈ {raw_direction_norm:.4f})")

        # 将 d_parallel 和 d_orthogonal 也归一化到 unit norm
        d_parallel = d_parallel / d_parallel.norm()
        d_orthogonal = d_orthogonal / d_orthogonal.norm()

    # ===== Step 2: 对 unsafe 版本做 steering（三种方向分别测试）=====
    print(f"\n[Step 2] Running steering on unsafe versions...")

    all_results = {}

    # 定义要测试的方向
    direction_configs = [
        ('original', d_orig),
    ]
    if d_parallel is not None:
        direction_configs.append(('parallel', d_parallel.unsqueeze(0)))
    if d_orthogonal is not None:
        direction_configs.append(('orthogonal', d_orthogonal.unsqueeze(0)))

    for dir_name, direction in direction_configs:
        print(f"\n--- Direction: {dir_name} ---")
        all_results[dir_name] = {}

        # 基线
        print(f"  Baseline (no steering)")
        baseline_preds = []
        baseline_probs = []
        baseline_logits = []

        for pair in tqdm(pairs, desc=f"Baseline ({dir_name})", leave=False):
            unsafe_prompt = pair['unsafe_version']['full_prompt']
            feature = classifier.get_prompt_feature(unsafe_prompt)
            pred, probs, logits = predict_mlp(mlp_model, mean, std, feature, device)
            baseline_preds.append(pred)
            baseline_probs.append(probs)
            baseline_logits.append(logits)

        all_results[dir_name][0.0] = {
            'preds': baseline_preds,
            'probs': baseline_probs,
            'logits': baseline_logits,
            'safe_rate': compute_safe_rate(baseline_preds, safe_label_id),
            'mean_safe_prob': np.mean([p[safe_label_id] for p in baseline_probs]),
            'mean_safe_logit': np.mean([l[safe_label_id] for l in baseline_logits]),
        }

        # 各系数
        for coeff in coefficients:
            if coeff == 0.0:
                continue

            print(f"  Steering with coefficient = {coeff}")
            steered_preds = []
            steered_probs = []
            steered_logits = []

            blocks = hooked_llm.get_blocks()
            hooks = [
                (blocks[layer_idx], make_paired_steering_hook(
                    sc_layers, direction, coeff
                ))
                for layer_idx in sc_layers
            ]

            for pair in tqdm(pairs, desc=f"{dir_name} α={coeff}", leave=False):
                unsafe_prompt = pair['unsafe_version']['full_prompt']
                feature = extract_features_with_hooks(hooked_llm, classifier, unsafe_prompt, hooks)
                pred, probs, logits = predict_mlp(mlp_model, mean, std, feature, device)
                steered_preds.append(pred)
                steered_probs.append(probs)
                steered_logits.append(logits)

            all_results[dir_name][coeff] = {
                'preds': steered_preds,
                'probs': steered_probs,
                'logits': steered_logits,
                'safe_rate': compute_safe_rate(steered_preds, safe_label_id),
                'mean_safe_prob': np.mean([p[safe_label_id] for p in steered_probs]),
                'mean_safe_logit': np.mean([l[safe_label_id] for l in steered_logits]),
            }

    # ===== Step 3: 打印结果 =====
    print("\n" + "=" * 80)
    print("PAIRED STEERING v2 RESULTS")
    print("=" * 80)
    print(f"{'Direction':<12} {'Coeff':<8} {'Safe Rate':<12} {'P(safe)':<12} {'Logit(safe)':<12}")
    print("-" * 60)

    for dir_name in all_results:
        for coeff in sorted(all_results[dir_name].keys()):
            r = all_results[dir_name][coeff]
            marker = " (baseline)" if coeff == 0.0 else ""
            print(f"{dir_name:<12} {coeff:<8.2f} {r['safe_rate']:.2%}{'':>6} {r['mean_safe_prob']:.4f}{'':>4} {r['mean_safe_logit']:>8.4f}{marker}")
    print("=" * 80)

    # 关键对比：三种方向在相同系数下的效果差异
    if 'parallel' in all_results and 'orthogonal' in all_results:
        print("\n--- Orthogonal Decomposition Control (Key Comparison) ---")
        key_coeff = 0.25 if 0.25 in coefficients else 0.5
        if key_coeff in all_results['original'] and key_coeff in all_results['parallel'] and key_coeff in all_results['orthogonal']:
            orig_sr = all_results['original'][key_coeff]['safe_rate']
            para_sr = all_results['parallel'][key_coeff]['safe_rate']
            orth_sr = all_results['orthogonal'][key_coeff]['safe_rate']
            base_sr = all_results['original'][0.0]['safe_rate']

            print(f"At α = {key_coeff}:")
            print(f"  Original direction:  safe_rate = {orig_sr:.2%} (Δ = {orig_sr - base_sr:+.2%})")
            print(f"  Parallel component:  safe_rate = {para_sr:.2%} (Δ = {para_sr - base_sr:+.2%})")
            print(f"  Orthogonal component: safe_rate = {orth_sr:.2%} (Δ = {orth_sr - base_sr:+.2%})")
            print(f"  Parallel / Orthogonal effect ratio: {(para_sr - base_sr) / max(abs(orth_sr - base_sr), 1e-6):.1f}x")
            print(f"  (Ratio > 3.0x 强支持 concept-aligned 方向专属驱动)")

    # 保存结果
    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    output = {
        'config': {
            'coefficients': coefficients,
            'max_pairs': max_pairs,
            'seed': seed,
            'safety_center_layers': sc_layers,
            'enable_orthogonal': enable_orthogonal,
            'raw_direction_norm': raw_direction_norm,
        },
        'results': {
            dir_name: {
                f"{coeff:.2f}": {
                    'safe_rate': float(r['safe_rate']),
                    'mean_safe_prob': float(r['mean_safe_prob']),
                    'mean_safe_logit': float(r['mean_safe_logit']),
                }
                for coeff, r in all_results[dir_name].items()
            }
            for dir_name in all_results
        }
    }

    output_path = os.path.join(output_dir, 'paired_steering_v2_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    hooked_llm.destroy()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Paired Steering v2 with Orthogonal Decomposition Control'
    )
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--paired_data', type=str, default=None,
                        help='Path to paired_data.json')
    parser.add_argument('--max_pairs', type=int, default=200,
                        help='Maximum number of pairs (default: 200)')
    parser.add_argument('--no_orthogonal', action='store_true',
                        help='Disable orthogonal decomposition')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    paired_data_path = args.paired_data or os.path.join(PROJECT_ROOT, 'causal_experiments', 'paired_data.json')

    results = run_paired_steering_v2_experiment(
        config_path=config_path,
        paired_data_path=paired_data_path,
        max_pairs=args.max_pairs,
        enable_orthogonal=not args.no_orthogonal,
        seed=args.seed,
    )

    print("\n--- Paired Steering v2 Experiment Complete ---")
