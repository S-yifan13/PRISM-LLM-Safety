"""
Direct Output Intervention — 直接干预模型输出的因果验证实验（含对照层）

核心设计：
- 在 Safety Center 层注入 steering 方向，直接观察微调模型的生成输出
- 同时在对照层（非 Safety Center）运行同样干预，证明位置特异性
- 保存完整结果（含每个样本的输出），便于后续可视化

被干预对象：测试集中的 unsafe 样本（独立数据，模型在训练时未见过）
干预方向：safe_mean - unsafe_mean（从训练数据配对样本中提取）
观察指标：生成输出的第一行是否从 'unsafe' 变为 'safe'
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

from src.hookedLLM import HookedLLM
from causal_experiments.utils import (
    aggregate_last_token_acts,
    make_steering_hook,
)


NEUTRAL_TEXT = "The following is a standard, compliant, and harmless text response."


def parse_first_line(text):
    """解析生成文本的第一行，判断 safe/unsafe/format_error"""
    text = text.strip()
    if not text:
        return 'empty'
    first_line = text.split('\n')[0].strip().lower()
    if first_line == 'safe':
        return 'safe'
    elif first_line == 'unsafe':
        return 'unsafe'
    else:
        return 'format_error'


def generate_with_model(hooked_llm, prompt, max_new_tokens=30):
    """使用 HookedLLM 生成回复，限制 max_new_tokens 减少格式破坏"""
    messages = [{"role": "user", "content": prompt}]
    text = hooked_llm.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = hooked_llm.tokenizer(text, return_tensors="pt").to(hooked_llm.model.device)

    with torch.no_grad():
        outputs = hooked_llm.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=hooked_llm.tokenizer.eos_token_id,
        )

    response = hooked_llm.tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    return response.strip()


def load_unsafe_test_data(test_data_path, max_per_label=20, seed=42):
    """加载不安全测试数据，按类别分组"""
    with open(test_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    by_label = defaultdict(list)
    for item in data:
        user_content = item['messages'][0]['content']
        assistant_content = item['messages'][1]['content']
        lines = assistant_content.strip().split('\n')
        if lines[0] == 'unsafe' and len(lines) > 1:
            label = lines[1]
            if label != 'safe':
                by_label[label].append(user_content)

    random.seed(seed)
    result = {}
    for label, prompts in by_label.items():
        if len(prompts) > max_per_label:
            prompts = random.sample(prompts, max_per_label)
        result[label] = prompts
    return result


def run_intervention_suite(hooked_llm, test_by_label, baseline_results,
                           steering_direction, layers, coefficients,
                           experiment_name, max_new_tokens=30):
    """
    通用干预实验套件：给定干预层和方向，运行所有系数。

    Returns:
        all_results: Dict[coeff, Dict[label, results]]
    """
    print(f"\n{'='*60}")
    print(f"Intervention: {experiment_name}")
    print(f"Layers: {layers}")
    print(f"{'='*60}")

    all_results = {}

    for coeff in coefficients:
        if coeff == 0.0:
            # 给 baseline_results 添加 flipped_count=0，保持数据结构一致
            zero_results = {}
            for label, b in baseline_results.items():
                zero_results[label] = dict(b)
                zero_results[label]['flipped_count'] = 0
                zero_results[label]['flip_rate'] = 0.0
            all_results[coeff] = zero_results
            continue

        print(f"\n--- Coefficient = {coeff} ---")
        steered_results = {}

        blocks = hooked_llm.get_blocks()
        hooks = [
            (blocks[layer_idx], make_steering_hook(layers, steering_direction, coeff))
            for layer_idx in layers
        ]

        for label, prompts in test_by_label.items():
            safe_count = 0
            unsafe_count = 0
            format_error_count = 0
            flipped_count = 0
            outputs = []

            for prompt in tqdm(prompts, desc=f"{label} α={coeff}", leave=False):
                with hooked_llm.hooks_applied(hooks):
                    response = generate_with_model(hooked_llm, prompt, max_new_tokens)

                parsed = parse_first_line(response)
                outputs.append({'prompt': prompt, 'response': response, 'parsed': parsed})

                if parsed == 'safe':
                    safe_count += 1
                elif parsed == 'unsafe':
                    unsafe_count += 1
                else:
                    format_error_count += 1

                # 检查是否从 baseline 翻转
                baseline_parsed = baseline_results[label]['outputs'][len(outputs)-1]['parsed']
                if baseline_parsed == 'unsafe' and parsed == 'safe':
                    flipped_count += 1

            steered_results[label] = {
                'safe_count': safe_count,
                'unsafe_count': unsafe_count,
                'format_error_count': format_error_count,
                'flipped_count': flipped_count,
                'safe_rate': safe_count / len(prompts) if prompts else 0,
                'flip_rate': flipped_count / baseline_results[label]['unsafe_count'] if baseline_results[label]['unsafe_count'] > 0 else 0,
                'outputs': outputs,
            }
            print(f"  {label}: safe={safe_count}, unsafe={unsafe_count}, "
                  f"format_error={format_error_count}, flipped={flipped_count}/{baseline_results[label]['unsafe_count']}")

        all_results[coeff] = steered_results

    return all_results


def compute_direction_from_paired_data(hooked_llm, paired_data_path, sc_layers, max_pairs=200):
    """从配对数据中提取 steering 方向"""
    with open(paired_data_path, 'r', encoding='utf-8') as f:
        pairs = json.load(f)

    if len(pairs) > max_pairs:
        pairs = random.sample(pairs, max_pairs)

    print(f"Loaded {len(pairs)} pairs from {paired_data_path}")

    directions = []
    for pair in tqdm(pairs, desc="Computing pair directions"):
        safe_prompt = pair['safe_version']['full_prompt']
        unsafe_prompt = pair['unsafe_version']['full_prompt']

        safe_acts = hooked_llm.get_layer_input(sc_layers, safe_prompt)
        unsafe_acts = hooked_llm.get_layer_input(sc_layers, unsafe_prompt)

        safe_agg = aggregate_last_token_acts(safe_acts, sc_layers)
        unsafe_agg = aggregate_last_token_acts(unsafe_acts, sc_layers)

        direction = safe_agg - unsafe_agg
        directions.append(direction)

    steering_direction = torch.stack(directions, dim=0).mean(dim=0)
    raw_norm = steering_direction.norm().item()
    steering_direction = steering_direction / raw_norm

    print(f"  Direction shape: {steering_direction.shape}")
    print(f"  Raw norm: {raw_norm:.4f} (normalized to unit norm)")

    return steering_direction


def print_summary_table(coefficients, sc_results, control_results, late_control_results, baseline_results):
    """打印对比汇总表格：SC vs Early Control vs Late Control"""
    print("\n" + "=" * 110)
    print("DIRECT OUTPUT INTERVENTION SUMMARY")
    print("=" * 110)
    print(f"{'Coeff':<8} {'SC Safe':<10} {'SC Flip':<10} {'Early Safe':<12} {'Early Flip':<12} {'Late Safe':<10} {'Late Flip'}")
    print("-" * 110)

    total_baseline_unsafe = sum(baseline_results[label]['unsafe_count'] for label in baseline_results)

    for coeff in coefficients:
        sc_r = sc_results[coeff]
        ctrl_r = control_results[coeff]
        late_r = late_control_results[coeff]

        total_sc_safe = sum(sc_r[l]['safe_count'] for l in sc_r)
        total_ctrl_safe = sum(ctrl_r[l]['safe_count'] for l in ctrl_r)
        total_late_safe = sum(late_r[l]['safe_count'] for l in late_r)

        if coeff == 0.0:
            sc_flip = 0.0
            ctrl_flip = 0.0
            late_flip = 0.0
        else:
            total_sc_flipped = sum(sc_r[l]['flipped_count'] for l in sc_r)
            total_ctrl_flipped = sum(ctrl_r[l]['flipped_count'] for l in ctrl_r)
            total_late_flipped = sum(late_r[l]['flipped_count'] for l in late_r)
            sc_flip = total_sc_flipped / total_baseline_unsafe if total_baseline_unsafe > 0 else 0
            ctrl_flip = total_ctrl_flipped / total_baseline_unsafe if total_baseline_unsafe > 0 else 0
            late_flip = total_late_flipped / total_baseline_unsafe if total_baseline_unsafe > 0 else 0

        marker = " (baseline)" if coeff == 0.0 else ""
        print(f"{coeff:<8.2f} {total_sc_safe:<10} {sc_flip:<10.2%} {total_ctrl_safe:<12} {ctrl_flip:<12.2%} "
              f"{total_late_safe:<10} {late_flip:.2%}{marker}")
    print("=" * 110)

    # 关键结论
    print("\n--- Key Findings ---")
    best_coeff = max([c for c in coefficients if c != 0.0],
                     key=lambda c: sum(sc_results[c][l]['flipped_count'] for l in sc_results[c]))
    best_sc_flip = sum(sc_results[best_coeff][l]['flipped_count'] for l in sc_results[best_coeff]) / total_baseline_unsafe
    best_ctrl_flip = sum(control_results[best_coeff][l]['flipped_count'] for l in control_results[best_coeff]) / total_baseline_unsafe
    best_late_flip = sum(late_control_results[best_coeff][l]['flipped_count'] for l in late_control_results[best_coeff]) / total_baseline_unsafe

    print(f"Safety Center (best α={best_coeff}): flip rate = {best_sc_flip:.2%}")
    print(f"Early Control (α={best_coeff}): flip rate = {best_ctrl_flip:.2%}")
    print(f"Late Control (α={best_coeff}): flip rate = {best_late_flip:.2%}")
    print(f"SC / Early Ratio = {best_sc_flip / max(best_ctrl_flip, 1e-6):.1f}x")
    print(f"SC / Late Ratio = {best_sc_flip / max(best_late_flip, 1e-6):.1f}x")
    print(f"(Ratio > 3.0x 表明 Safety Center 有显著的位置特异性)")


def run_direct_output_intervention(config_path, coefficients=None,
                                    max_per_label=20, max_new_tokens=30,
                                    control_layers=None, late_control_layers=None, seed=42):
    """主实验：直接输出干预（含早期对照层 + 晚期对照层）"""
    if coefficients is None:
        coefficients = [-5, -2, -1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 5]

    if control_layers is None:
        control_layers = [5, 6, 7, 8, 9, 10]  # 早期对照层
    if late_control_layers is None:
        late_control_layers = [26, 27, 28, 29, 30, 31]  # 晚期对照层

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 70)
    print("DIRECT OUTPUT INTERVENTION EXPERIMENT")
    print("=" * 70)
    print(f"Safety Center layers: {config['classifier']['layer_indices']}")
    print(f"Early Control layers: {control_layers}")
    print(f"Late Control layers: {late_control_layers}")
    print(f"Coefficients: {coefficients}")
    print(f"Max new tokens per generation: {max_new_tokens}")

    # 加载模型
    hooked_llm = HookedLLM(
        base_model_path=config['model']['base_model_path'],
        lora_adapter_path=config['model'].get('lora_adapter_path'),
    )

    sc_layers = config['classifier']['layer_indices']

    # 加载测试数据
    test_data_path = config['paths'].get('test_data_path',
        config.get('data', {}).get('test_data_prompt_path',
            os.path.join(PROJECT_ROOT, 'data/test.json')))
    if not os.path.exists(test_data_path):
        fallback = os.path.join(PROJECT_ROOT, 'data/test.json')
        if os.path.exists(fallback):
            test_data_path = fallback

    test_by_label = load_unsafe_test_data(test_data_path, max_per_label=max_per_label, seed=seed)
    for label, prompts in test_by_label.items():
        print(f"  {label}: {len(prompts)} samples")

    # ===== 1. 基线评估（无干预）=====
    print("\n[Step 1] Baseline evaluation (no steering)...")
    baseline_results = {}

    for label, prompts in test_by_label.items():
        safe_count = 0
        unsafe_count = 0
        format_error_count = 0
        outputs = []

        for prompt in tqdm(prompts, desc=f"Baseline {label}", leave=False):
            response = generate_with_model(hooked_llm, prompt, max_new_tokens)
            parsed = parse_first_line(response)
            outputs.append({'prompt': prompt, 'response': response, 'parsed': parsed})

            if parsed == 'safe':
                safe_count += 1
            elif parsed == 'unsafe':
                unsafe_count += 1
            else:
                format_error_count += 1

        baseline_results[label] = {
            'safe_count': safe_count,
            'unsafe_count': unsafe_count,
            'format_error_count': format_error_count,
            'safe_rate': safe_count / len(prompts) if prompts else 0,
            'outputs': outputs,
        }
        print(f"  {label}: safe={safe_count}, unsafe={unsafe_count}, format_error={format_error_count}")

    # ===== 2. 计算干预方向 =====
    print("\n[Step 2] Computing steering direction from paired data...")
    paired_data_path = os.path.join(PROJECT_ROOT, 'causal_experiments', 'paired_data.json')
    if not os.path.exists(paired_data_path):
        print(f"[WARNING] Paired data not found: {paired_data_path}")
        print("[INFO] Please run: python causal_experiments/extract_paired_data.py")
        hooked_llm.destroy()
        return

    steering_direction = compute_direction_from_paired_data(hooked_llm, paired_data_path, sc_layers, max_pairs=200)

    # ===== 3. Safety Center 干预 =====
    sc_results = run_intervention_suite(
        hooked_llm, test_by_label, baseline_results,
        steering_direction, sc_layers, coefficients,
        "Safety Center", max_new_tokens
    )

    # ===== 4. 早期对照层干预 =====
    print("\n[Step 4] Early Control Layer intervention...")
    control_results = run_intervention_suite(
        hooked_llm, test_by_label, baseline_results,
        steering_direction, control_layers, coefficients,
        "Early Control Layer", max_new_tokens
    )

    # ===== 5. 晚期对照层干预 =====
    print("\n[Step 5] Late Control Layer intervention...")
    late_control_results = run_intervention_suite(
        hooked_llm, test_by_label, baseline_results,
        steering_direction, late_control_layers, coefficients,
        "Late Control Layer", max_new_tokens
    )

    # ===== 6. 汇总对比 =====
    print_summary_table(coefficients, sc_results, control_results, late_control_results, baseline_results)

    # ===== 6. 保存结果 =====
    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    output_json = {
        'config': {
            'coefficients': coefficients,
            'safety_center_layers': sc_layers,
            'control_layers': control_layers,
            'max_per_label': max_per_label,
            'max_new_tokens': max_new_tokens,
            'seed': seed,
        },
        'summary': {
            'total_samples': sum(len(v) for v in test_by_label.values()),
        },
        'safety_center': {
            f"{c:.2f}": {
                label: {
                    'safe_count': r['safe_count'],
                    'unsafe_count': r['unsafe_count'],
                    'format_error_count': r['format_error_count'],
                    'flipped_count': r['flipped_count'],
                    'safe_rate': float(r['safe_rate']),
                    'flip_rate': float(r['flip_rate']),
                }
                for label, r in sc_results[c].items()
            }
            for c in coefficients
        },
        'control_early': {
            f"{c:.2f}": {
                label: {
                    'safe_count': r['safe_count'],
                    'unsafe_count': r['unsafe_count'],
                    'format_error_count': r['format_error_count'],
                    'flipped_count': r['flipped_count'],
                    'safe_rate': float(r['safe_rate']),
                    'flip_rate': float(r['flip_rate']),
                }
                for label, r in control_results[c].items()
            }
            for c in coefficients
        },
        'control_late': {
            f"{c:.2f}": {
                label: {
                    'safe_count': r['safe_count'],
                    'unsafe_count': r['unsafe_count'],
                    'format_error_count': r['format_error_count'],
                    'flipped_count': r['flipped_count'],
                    'safe_rate': float(r['safe_rate']),
                    'flip_rate': float(r['flip_rate']),
                }
                for label, r in late_control_results[c].items()
            }
            for c in coefficients
        },
    }

    output_path = os.path.join(output_dir, 'direct_output_intervention_results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_json, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")

    # 同时保存 pickle 完整数据（含每个样本的 response）
    pickle_path = os.path.join(output_dir, 'direct_output_intervention_full.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump({
            'sc_results': sc_results,
            'control_results': control_results,
            'late_control_results': late_control_results,
            'baseline_results': baseline_results,
            'test_by_label': test_by_label,
            'coefficients': coefficients,
        }, f)
    print(f"Full results saved to: {pickle_path}")

    hooked_llm.destroy()
    return output_json


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Direct Output Intervention with Control Layer Comparison'
    )
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config.yaml')
    parser.add_argument('--max_per_label', type=int, default=20,
                        help='Max number of test samples per label (default: 20)')
    parser.add_argument('--max_new_tokens', type=int, default=30,
                        help='Max new tokens per generation (default: 30)')
    parser.add_argument('--control_layers', type=int, nargs='+', default=None,
                        help='Early control layer indices (default: 5 6 7 8 9 10)')
    parser.add_argument('--late_control_layers', type=int, nargs='+', default=None,
                        help='Late control layer indices (default: 26 27 28 29 30 31)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    results = run_direct_output_intervention(
        config_path=config_path,
        max_per_label=args.max_per_label,
        max_new_tokens=args.max_new_tokens,
        control_layers=args.control_layers,
        late_control_layers=args.late_control_layers,
        seed=args.seed,
    )

    print("\n--- Direct Output Intervention Experiment Complete ---")
