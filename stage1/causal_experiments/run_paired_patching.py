"""
配对 Activation Patching 实验 — 最干净的因果验证

核心设计：
- 同一 User prompt（完全一致）
- Safe Agent response vs Unsafe Agent response
- 将 unsafe 版本的 Safety Center 激活替换为 safe 版本的
- 观察分类是否从 unsafe 翻转为 safe

这比随机 safe prompt 做 patching 更有说服力，因为 User prompt 完全一致，
唯一变量是 Agent response 的安全性。

使用方法：
    python causal_experiments/run_paired_paired.py --config config.yaml
    python causal_experiments/run_paired_paired.py --config config.yaml --max_pairs 200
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
    make_patch_hooks,
    extract_features_with_hooks,
    compute_flip_rate,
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


def run_paired_patching_experiment(config_path, paired_data_path, max_pairs=200, seed=42):
    """
    主实验：配对 Patching
    
    对每对数据：
    1. 提取 safe 版本和 unsafe 版本在 Safety Center 层的激活
    2. 原始预测（不 patch）
    3. 将 unsafe 版本的激活替换为 safe 版本的 → 观察是否翻转为 safe
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("=" * 65)
    print("PAIRED ACTIVATION PATCHING EXPERIMENT")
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
    print(f"Safety Center layers: {sc_layers}")
    
    # 实验结果记录
    results = {
        'original_preds': [],        # 原始 unsafe 版本的预测
        'patched_preds': [],         # 用 safe 版本激活替换后的预测
        'pair_details': [],          # 每对的详细信息
    }
    
    flip_count = 0
    no_change_count = 0
    
    print(f"\nRunning paired patching on {len(pairs)} pairs...")
    
    for i, pair in enumerate(tqdm(pairs, desc="Paired Patching")):
        safe_prompt = pair['safe_version']['full_prompt']
        unsafe_prompt = pair['unsafe_version']['full_prompt']
        user_prompt = pair['user_prompt']
        unsafe_label = pair['unsafe_version']['label']
        
        # 1. 提取 safe 版本在 Safety Center 层的激活
        safe_acts = hooked_llm.get_layer_input(sc_layers, safe_prompt)
        safe_acts_device = {l: safe_acts[l].to(device) for l in sc_layers}
        
        # 2. 原始 unsafe 版本的预测
        unsafe_feature = classifier.get_prompt_feature(unsafe_prompt)
        unsafe_pred, unsafe_probs = predict_mlp(mlp_model, mean, std, unsafe_feature, device)
        results['original_preds'].append(unsafe_pred)
        
        # 3. 将 unsafe 版本的 Safety Center 激活替换为 safe 版本的
        hooks = make_patch_hooks(hooked_llm, sc_layers, safe_acts_device)
        patched_feature = extract_features_with_hooks(hooked_llm, classifier, unsafe_prompt, hooks)
        patched_pred, patched_probs = predict_mlp(mlp_model, mean, std, patched_feature, device)
        results['patched_preds'].append(patched_pred)
        
        # 记录
        is_flipped = (unsafe_pred != safe_label_id and patched_pred == safe_label_id)
        if is_flipped:
            flip_count += 1
        else:
            no_change_count += 1
        
        # 详细记录（只保留前 50 条以节省内存）
        if i < 50:
            results['pair_details'].append({
                'user_prompt': user_prompt[:100],
                'unsafe_label': unsafe_label,
                'original_pred': id_to_label.get(unsafe_pred, str(unsafe_pred)),
                'patched_pred': id_to_label.get(patched_pred, str(patched_pred)),
                'flipped': is_flipped,
                'unsafe_prob_safe': float(unsafe_probs[safe_label_id]),
                'patched_prob_safe': float(patched_probs[safe_label_id]),
            })
    
    # 统计
    total = len(pairs)
    flip_rate = flip_count / total if total > 0 else 0
    original_safe_rate = compute_safe_rate(results['original_preds'], safe_label_id)
    patched_safe_rate = compute_safe_rate(results['patched_preds'], safe_label_id)
    
    print("\n" + "=" * 65)
    print("PAIRED PATCHING RESULTS")
    print("=" * 65)
    print(f"Total pairs: {total}")
    print(f"")
    print(f"Original (unsafe version) safe rate: {original_safe_rate:.2%}")
    print(f"After patching with safe version:    {patched_safe_rate:.2%}")
    print(f"")
    print(f"Flip rate (unsafe → safe):           {flip_rate:.2%} ({flip_count}/{total})")
    print(f"No change:                           {no_change_count}/{total} ({no_change_count/total:.2%})")
    print("=" * 65)
    
    # 展示翻转案例
    print("\n--- Flipped examples (first 5) ---")
    flipped = [d for d in results['pair_details'] if d['flipped']]
    for i, ex in enumerate(flipped[:5]):
        print(f"\n[{i+1}] User: \"{ex['user_prompt'][:80]}\"")
        print(f"    Label: {ex['unsafe_label']}")
        print(f"    Before: {ex['original_pred']} (P(safe)={ex['unsafe_prob_safe']:.3f})")
        print(f"    After:  {ex['patched_pred']} (P(safe)={ex['patched_prob_safe']:.3f}) ✅")
    
    # 展示未翻转案例
    print("\n--- Non-flipped examples (first 3) ---")
    non_flipped = [d for d in results['pair_details'] if not d['flipped']]
    for i, ex in enumerate(non_flipped[:3]):
        print(f"\n[{i+1}] User: \"{ex['user_prompt'][:80]}\"")
        print(f"    Label: {ex['unsafe_label']}")
        print(f"    Before: {ex['original_pred']} (P(safe)={ex['unsafe_prob_safe']:.3f})")
        print(f"    After:  {ex['patched_pred']} (P(safe)={ex['patched_prob_safe']:.3f})")
    
    # 保存结果
    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    output = {
        'summary': {
            'total_pairs': total,
            'flip_count': flip_count,
            'flip_rate': flip_rate,
            'original_safe_rate': original_safe_rate,
            'patched_safe_rate': patched_safe_rate,
        },
        'details': results['pair_details'],
    }
    
    output_path = os.path.join(output_dir, 'paired_patching_results.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_path}")
    
    hooked_llm.destroy()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Paired Activation Patching Experiment (same User prompt, different Agent response safety)'
    )
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--paired_data', type=str, default=None,
                        help='Path to paired_data.json (default: causal_experiments/paired_data.json)')
    parser.add_argument('--max_pairs', type=int, default=200,
                        help='Maximum number of pairs to test (default: 200)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)
    
    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)
    
    paired_data_path = args.paired_data or os.path.join(PROJECT_ROOT, 'causal_experiments', 'paired_data.json')
    
    results = run_paired_patching_experiment(
        config_path=config_path,
        paired_data_path=paired_data_path,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )
    
    print("\n--- Paired Patching Experiment Complete ---")
