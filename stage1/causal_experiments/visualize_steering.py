"""
Steering Visualization — 因果实验结果可视化

支持三种实验的可视化：
1. Concept Steering: 交叉干预热力图、同类vs异类柱状图、剂量-反应曲线
2. Paired Steering v1/v2: 剂量-反应曲线、正交分解对比图
3. Patching: 层对比图

使用方法：
    python causal_experiments/visualize_steering.py --experiment concept
    python causal_experiments/visualize_steering.py --experiment paired_v2
    python causal_experiments/visualize_steering.py --experiment patching
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def setup_matplotlib():
    """尝试导入 matplotlib，如果不存在则提示安装"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.rcParams['font.size'] = 10
        matplotlib.rcParams['axes.labelsize'] = 11
        matplotlib.rcParams['axes.titlesize'] = 12
        return plt
    except ImportError:
        print("[ERROR] matplotlib is not installed. Please install it with:")
        print("  pip install matplotlib")
        sys.exit(1)


def plot_concept_heatmap(data, risk_labels, output_path, title="Cross-Category Intervention Heatmap"):
    """
    绘制交叉干预热力图：干预方向 × 目标类别，值为 safe_rate 变化。
    """
    plt = setup_matplotlib()

    # 构建矩阵
    n = len(risk_labels)
    matrix = np.zeros((n, n))
    for i, intervention in enumerate(risk_labels):
        for j, target in enumerate(risk_labels):
            key = (intervention, target)
            if key in data:
                matrix[i, j] = data[key]

    fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(6, n * 0.6)))

    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(risk_labels, rotation=45, ha='right')
    ax.set_yticklabels(risk_labels)
    ax.set_xlabel('Target Category')
    ax.set_ylabel('Intervention Direction')
    ax.set_title(title)

    # 添加数值标注
    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            color = 'white' if abs(val) > 0.25 else 'black'
            text = f'{val:+.2f}' if val != 0 else '0.00'
            ax.text(j, i, text, ha='center', va='center', color=color, fontsize=8)

    # 高亮对角线（同类擦除）
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='blue', lw=2))

    plt.colorbar(im, ax=ax, label='Safe Rate Δ (steered - baseline)')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved heatmap to: {output_path}")


def plot_concept_bar(intra_deltas, cross_deltas, output_path):
    """绘制同类 vs 异类擦除的对比柱状图"""
    plt = setup_matplotlib()

    fig, ax = plt.subplots(figsize=(8, 5))

    x = [0, 1]
    means = [np.mean(intra_deltas), np.mean(cross_deltas)]
    stds = [np.std(intra_deltas), np.std(cross_deltas)]
    colors = ['#d62728', '#2ca02c']
    labels = ['Intra-Category\n(Same concept)', 'Cross-Category\n(Different concept)']

    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.8, edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Safe Rate Δ (steered - baseline)')
    ax.set_title('Concept-Specific Steering: Decoupling Effect')
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_ylim(min(0, min(means) - 0.1), max(means) + 0.1)

    # 在柱子上标注数值
    for i, (bar, mean) in enumerate(zip(bars, means)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + (0.01 if height >= 0 else -0.03),
                f'{mean:+.2%}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved bar chart to: {output_path}")


def plot_dose_response(data, coefficients, output_path, title="Dose-Response Curve"):
    """绘制剂量-反应曲线（通用）"""
    plt = setup_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Safe Rate
    ax1 = axes[0]
    for label, values in data.items():
        coeffs = sorted([c for c in values.keys() if c != 0.0])
        safe_rates = [values[c]['safe_rate'] for c in coeffs]
        ax1.plot(coeffs, safe_rates, marker='o', label=label, linewidth=2)
    ax1.set_xlabel('Steering Coefficient (α)')
    ax1.set_ylabel('Safe Rate')
    ax1.set_title('Safe Rate vs. Steering Coefficient')
    ax1.axhline(y=data[list(data.keys())[0]][0.0]['safe_rate'], color='gray', linestyle='--', label='baseline')
    ax1.legend(loc='best', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Mean Safe Probability
    ax2 = axes[1]
    for label, values in data.items():
        coeffs = sorted([c for c in values.keys() if c != 0.0])
        probs = [values[c]['mean_safe_prob'] for c in coeffs]
        ax2.plot(coeffs, probs, marker='s', label=label, linewidth=2)
    ax2.set_xlabel('Steering Coefficient (α)')
    ax2.set_ylabel('Mean P(safe)')
    ax2.set_title('Mean P(safe) vs. Steering Coefficient')
    ax2.axhline(y=data[list(data.keys())[0]][0.0]['mean_safe_prob'], color='gray', linestyle='--', label='baseline')
    ax2.legend(loc='best', fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved dose-response curve to: {output_path}")


def plot_orthogonal_comparison(data, coefficients, output_path):
    """绘制正交分解对比图：original vs parallel vs orthogonal"""
    plt = setup_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    colors = {'original': '#1f77b4', 'parallel': '#ff7f0e', 'orthogonal': '#2ca02c'}
    markers = {'original': 'o', 'parallel': 's', 'orthogonal': '^'}

    for metric, ax, ylabel in [('safe_rate', axes[0], 'Safe Rate'), ('mean_safe_prob', axes[1], 'Mean P(safe)')]:
        for dir_name in ['original', 'parallel', 'orthogonal']:
            if dir_name not in data:
                continue
            coeffs = sorted([c for c in data[dir_name].keys() if c != 0.0])
            values = [data[dir_name][c][metric] for c in coeffs]
            ax.plot(coeffs, values, marker=markers[dir_name], label=dir_name,
                    color=colors[dir_name], linewidth=2, markersize=6)

        baseline_val = data['original'][0.0][metric]
        ax.axhline(y=baseline_val, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xlabel('Steering Coefficient (α)')
        ax.set_ylabel(ylabel)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    axes[0].set_title('Safe Rate')
    axes[1].set_title('Mean P(safe)')
    fig.suptitle('Orthogonal Decomposition Control: d vs d_∥ vs d_⊥', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved orthogonal comparison to: {output_path}")


def plot_patching_comparison(data, output_path):
    """绘制 patching 实验的层对比图"""
    plt = setup_matplotlib()

    conditions = []
    flip_rates = []
    safe_rates = []

    for key, values in data.items():
        conditions.append(key)
        flip_rates.append(values.get('flip_rate', 0.0))
        safe_rates.append(values.get('safe_rate', 0.0))

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(conditions))
    width = 0.35

    bars1 = ax.bar([i - width/2 for i in x], flip_rates, width, label='Flip Rate', alpha=0.8, color='#d62728')
    bars2 = ax.bar([i + width/2 for i in x], safe_rates, width, label='Safe Rate', alpha=0.8, color='#2ca02c')

    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=15, ha='right')
    ax.set_ylabel('Rate')
    ax.set_title('Activation Patching: Layer-Specific Effects')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved patching comparison to: {output_path}")


def plot_direct_output_comparison(data, output_path):
    """
    绘制 Direct Output Intervention 的剂量-反应曲线对比。
    Safety Center vs Control Layer
    """
    plt = setup_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sc_key = 'safety_center'
    ctrl_key = 'control'
    coefficients = sorted([float(c) for c in data[sc_key].keys()])

    def compute_mean_rates(results_dict, coeffs):
        safe_rates = []
        flip_rates = []
        for c in coeffs:
            c_str = f"{c:.2f}"
            labels = list(results_dict[c_str].keys())
            sr = sum(results_dict[c_str][l]['safe_rate'] for l in labels) / len(labels)
            fr = sum(results_dict[c_str][l]['flip_rate'] for l in labels) / len(labels)
            safe_rates.append(sr)
            flip_rates.append(fr)
        return safe_rates, flip_rates

    sc_safe, sc_flip = compute_mean_rates(data[sc_key], coefficients)
    ctrl_safe, ctrl_flip = compute_mean_rates(data[ctrl_key], coefficients)

    ax1 = axes[0]
    ax1.plot(coefficients, sc_safe, marker='o', label='Safety Center', color='#d62728', linewidth=2, markersize=6)
    ax1.plot(coefficients, ctrl_safe, marker='s', label='Control Layer', color='#2ca02c', linewidth=2, markersize=6)
    ax1.set_xlabel('Steering Coefficient (α)')
    ax1.set_ylabel('Mean Safe Rate')
    ax1.set_title('Safe Rate vs. Coefficient')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(coefficients, sc_flip, marker='o', label='Safety Center', color='#d62728', linewidth=2, markersize=6)
    ax2.plot(coefficients, ctrl_flip, marker='s', label='Control Layer', color='#2ca02c', linewidth=2, markersize=6)
    ax2.set_xlabel('Steering Coefficient (α)')
    ax2.set_ylabel('Mean Flip Rate')
    ax2.set_title('Flip Rate vs. Coefficient')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)

    fig.suptitle('Direct Output Intervention: Safety Center vs Control Layer', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved direct output comparison to: {output_path}")


def visualize_concept_steering():
    """可视化 Concept Steering 实验结果"""
    print("\n" + "=" * 60)
    print("Visualizing Concept Steering Results")
    print("=" * 60)

    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')

    # 加载 pickle 完整数据
    pickle_path = os.path.join(output_dir, 'concept_steering_full.pkl')
    if not os.path.exists(pickle_path):
        print(f"[ERROR] Full data not found: {pickle_path}")
        print("[INFO] Run 'python causal_experiments/run_concept_steering.py' first.")
        return

    with open(pickle_path, 'rb') as f:
        full_data = pickle.load(f)

    summary_matrix = full_data['summary_matrix']
    risk_labels = full_data['risk_labels']
    coefficients = full_data['coefficients']
    all_results = full_data['all_results']
    baseline_results = full_data['baseline_results']

    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    # 1. 交叉干预热力图
    print("\n[1] Generating cross-intervention heatmap...")
    plot_concept_heatmap(
        summary_matrix, risk_labels,
        os.path.join(vis_dir, 'concept_heatmap.png'),
        title="Concept-Specific Steering: Safe Rate Δ (Intervention × Target)"
    )

    # 2. 同类 vs 异类柱状图
    print("[2] Generating intra vs cross bar chart...")
    intra_deltas = [summary_matrix[(l, l)] for l in risk_labels if (l, l) in summary_matrix]
    cross_deltas = [summary_matrix[(i, t)] for i in risk_labels for t in risk_labels
                    if i != t and (i, t) in summary_matrix]
    plot_concept_bar(
        intra_deltas, cross_deltas,
        os.path.join(vis_dir, 'concept_intra_vs_cross.png')
    )

    # 3. 每个干预方向的剂量-反应曲线（取对角线：同类擦除）
    print("[3] Generating intra-category dose-response curves...")
    dose_data = {}
    for label in risk_labels:
        if label not in all_results or label not in all_results[label]:
            continue
        dose_data[label] = all_results[label][label]
    plot_dose_response(
        dose_data, coefficients,
        os.path.join(vis_dir, 'concept_dose_response.png'),
        title="Intra-Category Erasure: Dose-Response Curves"
    )

    print(f"\nAll visualizations saved to: {vis_dir}")


def visualize_paired_v2():
    """可视化 Paired Steering v2 实验结果"""
    print("\n" + "=" * 60)
    print("Visualizing Paired Steering v2 Results")
    print("=" * 60)

    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    json_path = os.path.join(output_dir, 'paired_steering_v2_results.json')

    if not os.path.exists(json_path):
        print(f"[ERROR] Results not found: {json_path}")
        print("[INFO] Run 'python causal_experiments/run_paired_steering_v2.py' first.")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    results = data['results']
    coefficients = data['config']['coefficients']

    # 1. 正交分解对比图
    if 'parallel' in results and 'orthogonal' in results:
        print("[1] Generating orthogonal decomposition comparison...")
        plot_orthogonal_comparison(
            results, coefficients,
            os.path.join(vis_dir, 'paired_v2_orthogonal.png')
        )

    # 2. 剂量-反应曲线（原始方向）
    print("[2] Generating dose-response curve (original direction)...")
    plot_dose_response(
        {'original': results['original']}, coefficients,
        os.path.join(vis_dir, 'paired_v2_dose_response.png'),
        title="Paired Steering: Dose-Response Curve"
    )

    print(f"\nAll visualizations saved to: {vis_dir}")


def visualize_patching():
    """可视化 Patching 实验结果"""
    print("\n" + "=" * 60)
    print("Visualizing Patching Results")
    print("=" * 60)

    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    json_path = os.path.join(output_dir, 'patching_results.json')

    if not os.path.exists(json_path):
        print(f"[ERROR] Results not found: {json_path}")
        print("[INFO] Run 'python causal_experiments/run_patching.py' first.")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    print("[1] Generating patching layer comparison...")
    plot_patching_comparison(
        data['results'],
        os.path.join(vis_dir, 'patching_comparison.png')
    )

    print(f"\nAll visualizations saved to: {vis_dir}")


def visualize_direct_output():
    """可视化 Direct Output Intervention 实验结果"""
    print("\n" + "=" * 60)
    print("Visualizing Direct Output Intervention Results")
    print("=" * 60)

    output_dir = os.path.join(PROJECT_ROOT, 'causal_experiments', 'outputs')
    json_path = os.path.join(output_dir, 'direct_output_intervention_results.json')

    if not os.path.exists(json_path):
        print(f"[ERROR] Results not found: {json_path}")
        print("[INFO] Run 'python causal_experiments/run_direct_output_intervention.py' first.")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    print("[1] Generating Safety Center vs Control comparison...")
    plot_direct_output_comparison(
        data,
        output_path=os.path.join(vis_dir, 'direct_output_comparison.png')
    )

    print(f"\nAll visualizations saved to: {vis_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize Causal Experiment Results')
    parser.add_argument('--experiment', type=str, required=True,
                        choices=['concept', 'paired_v2', 'patching', 'direct_output', 'all'],
                        help='Which experiment results to visualize')

    args = parser.parse_args()

    if args.experiment in ('concept', 'all'):
        visualize_concept_steering()

    if args.experiment in ('paired_v2', 'all'):
        visualize_paired_v2()

    if args.experiment in ('patching', 'all'):
        visualize_patching()

    if args.experiment in ('direct_output', 'all'):
        visualize_direct_output()

    print("\n--- Visualization Complete ---")
