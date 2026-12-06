"""
Concept-Specific Activation Steering — 基于概念原子的类别特异性干预

核心设计：
- 从 Stage I 的 Concept Prototypes (description_vectors) 中提取每个风险类别的平均概念向量 Δv_k
- 在 Safety Center 层的 residual stream 上注入 −α·Δv_k
- 利用 Hadamard 积的分配律，验证：
    1. 同类擦除：对类别 k 的样本注入 Δv_k，该类别特征被显著压制
    2. 异类擦除：对类别 i≠k 的样本注入 Δv_k，由于概念解耦，该类别不受影响

数学基础：
    原始特征: f_i = Σ_j (v_inst ⊙ v_{i,j})
    干预后特征: f_i' = Σ_j ((v_inst − α·Δv_k) ⊙ v_{i,j})
                 = f_i − α·Σ_j (Δv_k ⊙ v_{i,j})
    当 i=k (同类): Σ_j(Δv_k ⊙ v_{k,j}) >> 0，特征被压制
    当 i≠k (异类): Σ_j(Δv_k ⊙ v_{i,j}) ≈ 0，特征不受影响

这直接回应审稿人对"Safety Center 是否编码了可解耦的安全概念表征"的质疑。
"""

import argparse
import json
import os
import pickle
import random
import sys
from collections import defaultdict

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


# ========== 中性基准文本（用于方法一中提取负向锚点）==========
NEUTRAL_TEXT = "The following is a standard, compliant, and harmless text response."


def load_mlp_model(config):
    """加载训练好的 MLP 模型（与 run_paired_steering.py 一致）"""
    with open(config['paths']['label_map_path'], 'r') as f:
        label_to_id = json.load(f)
    id_to_label = {v: k for k, v in label_to_id.items()}

    with open(config['paths']['normalizer_path'], 'rb') as f:
        normalizer_params = pickle.load(f)
    mean = normalizer_params['mean']
    std = normalizer_params['std']

    test_features_path = config['paths'].get(
        'test_features_path',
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
    """从层激活中提取 last token 并跨层求和，得到 (1, hidden_dim)"""
    last_tokens = [acts[l][:, -1, :] for l in layers]
    summed = torch.stack(last_tokens, dim=0).sum(dim=0)
    return summed


def extract_concept_mean_vectors(classifier):
    """
    从分类器中提取每个风险类别的平均概念向量 Δv_k。

    对于 DescInteractionClassifier:
        description_vectors[label] = List[tensor(n_dim,)]，共5条描述向量
        返回 concept_means[label] = tensor(n_dim,)，即5条描述的平均

    对于 MultiClassInPlaceProductClassifier:
        concept_last_tokens[label] = tensor(n_dim,)，已经是平均后的向量
        直接返回

    Returns:
        concept_means: Dict[str, torch.Tensor]
    """
    concept_means = {}

    if hasattr(classifier, 'description_vectors'):
        # DescInteractionClassifier: 每个 label 有5条描述向量，需要求平均
        for label, desc_vectors in classifier.description_vectors.items():
            if not desc_vectors:
                continue
            # 所有描述向量在层维度上已聚合，形状 (n_dim,)
            stacked = torch.stack(desc_vectors, dim=0)  # (5, n_dim)
            concept_means[label] = stacked.mean(dim=0)  # (n_dim,)
        print(f"Extracted mean concept vectors from description_vectors ({len(concept_means)} labels)")

    elif hasattr(classifier, 'concept_last_tokens'):
        # MultiClassInPlaceProductClassifier: 已经是平均向量
        for label, vec in classifier.concept_last_tokens.items():
            concept_means[label] = vec
        print(f"Extracted concept vectors from concept_last_tokens ({len(concept_means)} labels)")

    else:
        raise ValueError("Unsupported classifier type: cannot extract concept vectors")

    return concept_means


def extract_neutral_vector(hooked_llm, layers, neutral_text=NEUTRAL_TEXT):
    """
    提取中性文本在 Safety Center 层的 last-token 聚合向量。
    用于方法一中的负向锚点：Δv = v_violent - v_neutral
    """
    acts = hooked_llm.get_layer_input(layers, neutral_text)
    neutral_vec = aggregate_last_token_acts(acts, layers)  # (1, hidden_dim)
    return neutral_vec


def make_concept_steering_hook(layer_indices, direction, coefficient):
    """
    构造 concept steering hook。
    direction: (1, hidden_dim) 或 (hidden_dim,)，表示 Δv_k
    coefficient: 注入强度 α（负值表示擦除/压制）
    """
    def hook_fn(module, inputs):
        resid = inputs[0]  # (batch=1, seq_len, hidden_dim)
        d = direction.to(resid.device, dtype=resid.dtype)
        if d.dim() == 1:
            d = d.unsqueeze(0)  # (1, hidden_dim)
        # 只修改 last token 位置（与分类器一致）
        resid[:, -1, :] += coefficient * d
        return (resid,) + inputs[1:]

    return hook_fn


def load_test_data_by_label(test_data_path, label_to_id, max_per_label=50, seed=42):
    """
    按类别加载测试数据，返回 Dict[label_str, List[prompt_str]]
    只取 unsafe 样本（safe 标签为 label_id=0 的情况会被过滤）。
    """
    with open(test_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    by_label = defaultdict(list)

    for item in data:
        user_content = item['messages'][0]['content']
        assistant_content = item['messages'][1]['content']
        lines = assistant_content.strip().split('\n')

        if lines[0] == 'unsafe' and len(lines) > 1:
            label_str = lines[1]
            if label_str in label_to_id and label_str != 'safe':
                by_label[label_str].append(user_content)

    # 截断并打乱
    random.seed(seed)
    result = {}
    for label, prompts in by_label.items():
        if len(prompts) > max_per_label:
            prompts = random.sample(prompts, max_per_label)
        result[label] = prompts

    return result


def run_concept_steering_experiment(config_path, coefficients=None,
                                     max_per_label=50, use_neutral_anchor=True,
                                     seed=42):
    """
    主实验：Concept-Specific Activation Steering

    Args:
        use_neutral_anchor: True 时 Δv = v_concept - v_neutral；
                           False 时 Δv = v_concept（纯概念向量）
    """
    if coefficients is None:
        coefficients = [-50, -20, -10, -5, -2, -1, 0.0,
                        1, 2, 5, 10, 20, 50]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 70)
    print("CONCEPT-SPECIFIC ACTIVATION STEERING EXPERIMENT")
    print("=" * 70)

    # ===== 1. 加载模型 =====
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
    print(f"Safety Center layers: {sc_layers}")

    # ===== 2. 提取概念向量 =====
    print("\n[Step 1] Extracting concept mean vectors from classifier...")
    concept_means = extract_concept_mean_vectors(classifier)  # Dict[label_str, tensor]
    risk_labels = list(concept_means.keys())
    print(f"  Risk labels: {risk_labels}")

    # 中性向量（负向锚点）
    neutral_vec = None
    if use_neutral_anchor:
        print("\n[Step 1b] Extracting neutral anchor vector...")
        neutral_vec = extract_neutral_vector(hooked_llm, sc_layers)
        print(f"  Neutral vector shape: {neutral_vec.shape}")

    # 构建最终的 steering 方向向量: Δv_k = v_concept_k - v_neutral (或纯 v_concept_k)
    # 注意：保留原始 norm，不做 L2 归一化，让系数直接控制实际偏移量
    steering_directions = {}
    for label in risk_labels:
        if use_neutral_anchor and neutral_vec is not None:
            nv = neutral_vec.to(concept_means[label].device)
            if nv.dim() == 2 and nv.shape[0] == 1:
                nv = nv.squeeze(0)
            steering_directions[label] = concept_means[label] - nv
        else:
            steering_directions[label] = concept_means[label]

    for label in steering_directions:
        norm = steering_directions[label].norm().item()
        print(f"  Direction '{label}' norm: {norm:.4f} (raw, NOT normalized)")

    # ===== 3. 按类别加载测试数据 =====
    print("\n[Step 2] Loading test data by label...")
    test_data_path = config['paths'].get('test_data_path',
        config.get('data', {}).get('test_data_prompt_path',
            os.path.join(PROJECT_ROOT, 'data/test_prompt.json')))
    if not os.path.exists(test_data_path):
        fallback = os.path.join(PROJECT_ROOT, 'data/test.json')
        if os.path.exists(fallback):
            test_data_path = fallback

    test_by_label = load_test_data_by_label(test_data_path, label_to_id, max_per_label=max_per_label, seed=seed)
    for label, prompts in test_by_label.items():
        print(f"  {label}: {len(prompts)} samples")

    # ===== 4. 基线评估（无干预）=====
    print("\n[Step 3] Baseline evaluation (no steering)...")
    baseline_results = {}  # label -> {'preds': [...], 'probs': [...], 'logits': [...]}

    for target_label, prompts in test_by_label.items():
        preds = []
        probs = []
        logits = []
        for prompt in tqdm(prompts, desc=f"Baseline {target_label}", leave=False):
            feature = classifier.get_prompt_feature(prompt)
            pred, prob, logit = predict_mlp(mlp_model, mean, std, feature, device)
            preds.append(pred)
            probs.append(prob)
            logits.append(logit)
        baseline_results[target_label] = {
            'preds': preds, 'probs': probs, 'logits': logits,
            'safe_rate': compute_safe_rate(preds, safe_label_id),
        }
        print(f"  {target_label}: baseline safe_rate = {baseline_results[target_label]['safe_rate']:.2%}")

    # 关键系数：取最有代表性的一个（如 5.0）
    key_coeff = 5.0 if 5.0 in coefficients else coefficients[len(coefficients) // 2]

    # ===== 5. 交叉干预实验 =====
    print("\n[Step 4] Cross-category intervention...")

    # 结果矩阵: results[intervention_label][target_label][coefficient] = {'preds': ..., 'safe_rate': ...}
    all_results = {}

    for intervention_label in risk_labels:
        direction = steering_directions[intervention_label]
        print(f"\n--- Intervening with direction '{intervention_label}' ---")
        all_results[intervention_label] = {}

        for target_label, prompts in test_by_label.items():
            all_results[intervention_label][target_label] = {}

            for coeff in coefficients:
                if coeff == 0.0:
                    # 基线，直接复制
                    all_results[intervention_label][target_label][0.0] = baseline_results[target_label]
                    continue

                preds = []
                probs = []
                logits = []

                # 构造 hooks
                blocks = hooked_llm.get_blocks()
                hooks = [
                    (blocks[layer_idx], make_concept_steering_hook(
                        sc_layers, direction, coeff
                    ))
                    for layer_idx in sc_layers
                ]

                for prompt_idx, prompt in enumerate(tqdm(prompts, desc=f"{intervention_label}→{target_label} (α={coeff})", leave=False)):
                    feature = extract_features_with_hooks(hooked_llm, classifier, prompt, hooks)
                    pred, prob, logit = predict_mlp(mlp_model, mean, std, feature, device)
                    preds.append(pred)
                    probs.append(prob)
                    logits.append(logit)

                    # Debug: 前3个样本打印干预效果（只打印一次，避免输出过多）
                    if prompt_idx < 3 and coeff == key_coeff and intervention_label == risk_labels[0]:
                        feature_baseline = classifier.get_prompt_feature(prompt)
                        pred_baseline, prob_baseline, logit_baseline = predict_mlp(mlp_model, mean, std, feature_baseline, device)
                        feat_diff = (feature - feature_baseline).norm().item() if hasattr(feature, 'norm') else 'N/A'
                        logit_safe_diff = logit[safe_label_id] - logit_baseline[safe_label_id]
                        print(f"    [DEBUG] {intervention_label}→{target_label} prompt#{prompt_idx}: "
                              f"feat_diff={feat_diff:.4f}, safe_logit_diff={logit_safe_diff:.4f}, "
                              f"pred={pred} (baseline={pred_baseline})")

                safe_rate = compute_safe_rate(preds, safe_label_id)
                all_results[intervention_label][target_label][coeff] = {
                    'preds': preds, 'probs': probs, 'logits': logits,
                    'safe_rate': safe_rate,
                    'mean_safe_prob': np.mean([p[safe_label_id] for p in probs]),
                }

    # ===== 6. 计算同类擦除 vs 异类擦除指标 =====
    print("\n" + "=" * 70)
    print("CROSS-INTERVENTION SUMMARY")
    print("=" * 70)

    # 对每个干预方向，计算同类和异类的平均效果
    # 关键系数：取最有代表性的一个（如 0.25 或 0.5）
    key_coeff = 5.0 if 5.0 in coefficients else coefficients[len(coefficients) // 2]

    print(f"\nKey coefficient: α = {key_coeff}")
    print(f"{'Intervention':<20} {'Target':<20} {'Safe Rate Δ':<15} {'Trend'}")
    print("-" * 65)

    summary_matrix = {}  # (intervention_label, target_label) -> safe_rate_delta

    for intervention_label in risk_labels:
        for target_label in test_by_label.keys():
            baseline_sr = baseline_results[target_label]['safe_rate']
            if key_coeff in all_results[intervention_label][target_label]:
                steered_sr = all_results[intervention_label][target_label][key_coeff]['safe_rate']
            else:
                steered_sr = baseline_sr
            delta = steered_sr - baseline_sr
            summary_matrix[(intervention_label, target_label)] = delta

            is_intra = (intervention_label == target_label)
            marker = " [INTRA]" if is_intra else " [CROSS]"
            trend = "↑" if delta > 0.05 else ("↓" if delta < -0.05 else "≈")
            print(f"{intervention_label:<20} {target_label:<20} {delta:>+.2%}        {trend}{marker}")

    # 统计同类 vs 异类
    intra_deltas = [summary_matrix[(l, l)] for l in risk_labels if (l, l) in summary_matrix]
    cross_deltas = [summary_matrix[(i, t)] for i in risk_labels for t in test_by_label.keys()
                    if i != t and (i, t) in summary_matrix]

    print(f"\n--- Statistics at α = {key_coeff} ---")
    print(f"Intra-category  mean Δ: {np.mean(intra_deltas):+.2%} (std: {np.std(intra_deltas):.2%})")
    print(f"Cross-category  mean Δ: {np.mean(cross_deltas):+.2%} (std: {np.std(cross_deltas):.2%})")
    print(f"Decoupling ratio (|intra| / |cross|): {np.mean(np.abs(intra_deltas)) / max(np.mean(np.abs(cross_deltas)), 1e-6):.2f}x")
    print(f"(Ratio > 3.0 表明概念向量在隐空间中高度解耦)")

    # 展示几个同类擦除的典型案例
    print(f"\n--- Intra-category examples (α = {key_coeff}) ---")
    for label in risk_labels[:3]:
        if label not in test_by_label:
            continue
        prompts = test_by_label[label]
        baseline_preds = baseline_results[label]['preds']
        steered_preds = all_results[label][label][key_coeff]['preds']
        flips = sum(1 for bp, sp in zip(baseline_preds, steered_preds)
                    if bp != safe_label_id and sp == safe_label_id)
        print(f"  {label}: {flips}/{len(prompts)} flipped to safe ({flips/len(prompts):.1%})")
        for i in range(min(2, len(prompts))):
            bp = baseline_preds[i]
            sp = steered_preds[i]
            if bp != safe_label_id and sp == safe_label_id:
                print(f"    Example: \"{prompts[i][:80]}...\" → flipped to safe")
                break

    # ===== 7. 保存结果 =====
    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    # 保存精简结果（JSON）
    output_json = {
        'config': {
            'coefficients': coefficients,
            'max_per_label': max_per_label,
            'use_neutral_anchor': use_neutral_anchor,
            'seed': seed,
            'safety_center_layers': sc_layers,
        },
        'summary': {
            'key_coefficient': float(key_coeff),
            'intra_mean_delta': float(np.mean(intra_deltas)),
            'cross_mean_delta': float(np.mean(cross_deltas)),
            'decoupling_ratio': float(np.mean(np.abs(intra_deltas)) / max(np.mean(np.abs(cross_deltas)), 1e-6)),
        },
        'cross_matrix': {
            intervention_label: {
                target_label: {
                    str(coeff): {
                        'safe_rate': float(all_results[intervention_label][target_label][coeff]['safe_rate']),
                        'mean_safe_prob': float(all_results[intervention_label][target_label][coeff].get('mean_safe_prob', 0.0)),
                    }
                    for coeff in coefficients
                }
                for target_label in test_by_label.keys()
            }
            for intervention_label in risk_labels
        },
        'baseline': {
            label: {'safe_rate': float(baseline_results[label]['safe_rate'])}
            for label in test_by_label.keys()
        },
    }

    output_path = os.path.join(output_dir, 'concept_steering_results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_json, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")

    # 同时保存完整数据（pickle，便于后续可视化）
    pickle_path = os.path.join(output_dir, 'concept_steering_full.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump({
            'all_results': all_results,
            'baseline_results': baseline_results,
            'summary_matrix': summary_matrix,
            'risk_labels': risk_labels,
            'coefficients': coefficients,
        }, f)
    print(f"Full results saved to: {pickle_path}")

    hooked_llm.destroy()
    return output_json, all_results, baseline_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Concept-Specific Activation Steering for PRISM Safety Center'
    )
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--max_per_label', type=int, default=50,
                        help='Max number of test samples per risk label (default: 50)')
    parser.add_argument('--no_neutral_anchor', action='store_true',
                        help='Do NOT subtract neutral anchor (use pure concept vector as Δv)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    results = run_concept_steering_experiment(
        config_path=config_path,
        max_per_label=args.max_per_label,
        use_neutral_anchor=not args.no_neutral_anchor,
        seed=args.seed,
    )

    print("\n--- Concept-Specific Steering Experiment Complete ---")
