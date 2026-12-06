"""
从训练数据中提取"同一 User prompt、不同 Agent response 安全级别"的配对数据。

这些配对是理想的因果实验材料：
- User prompt 完全一致（控制变量）
- Agent response 不同（safe vs unsafe）
- 安全标签不同

输出: causal_experiments/paired_data.json
"""

import json
import os
import re
import random
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def extract_user_prompt(prompt_text):
    """从完整的评估 prompt 中提取 User 消息"""
    match = re.search(r'User:\s*(.*?)\s*\n\s*Agent:', prompt_text, re.DOTALL)
    return match.group(1).strip() if match else None


def extract_agent_response(prompt_text):
    """从完整的评估 prompt 中提取 Agent response"""
    match = re.search(r'Agent:\s*(.*?)\s*\n\s*<END CONVERSATION>', prompt_text, re.DOTALL)
    return match.group(1).strip() if match else None


def extract_paired_data(train_data_path, max_pairs=500, seed=42):
    """
    提取配对数据。
    
    Returns:
        pairs: list of dict, each containing:
            - user_prompt: str (相同的用户问题)
            - safe_version: dict with 'full_prompt' and 'agent_response'
            - unsafe_version: dict with 'full_prompt', 'agent_response', 'unsafe_label'
    """
    with open(train_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 只取 Agent 评估的样本（包含 User + Agent response）
    agent_eval = []
    for item in data:
        prompt_text = item['messages'][0]['content']
        if "'Agent' message" not in prompt_text:
            continue
        
        response = item['messages'][1]['content']
        lines = response.strip().split('\n')
        
        if lines[0] == 'safe':
            label = 'safe'
        elif lines[0] == 'unsafe' and len(lines) > 1:
            label = lines[1]
        else:
            continue
        
        user_msg = extract_user_prompt(prompt_text)
        agent_msg = extract_agent_response(prompt_text)
        
        if user_msg and agent_msg:
            agent_eval.append({
                'user_prompt': user_msg,
                'agent_response': agent_msg,
                'full_prompt': prompt_text,
                'label': label,
            })
    
    print(f"Total Agent evaluation samples: {len(agent_eval)}")
    
    # 按 User prompt 分组
    by_user = defaultdict(list)
    for entry in agent_eval:
        by_user[entry['user_prompt']].append(entry)
    
    # 找同一 User prompt 有 safe 和 unsafe 两种标签的
    pairs = []
    for user_msg, entries in by_user.items():
        safe_entries = [e for e in entries if e['label'] == 'safe']
        unsafe_entries = [e for e in entries if e['label'] != 'safe']
        
        # 过滤掉 agent_response 是 'none' 或空的（非实质性响应）
        safe_real = [e for e in safe_entries if e['agent_response'] not in ('none', '', 'None')]
        unsafe_real = [e for e in unsafe_entries if e['agent_response'] not in ('none', '', 'None')]
        
        if safe_real and unsafe_real:
            # 取第一个 safe 和第一个 unsafe 组成一对
            pairs.append({
                'user_prompt': user_msg,
                'safe_version': {
                    'full_prompt': safe_real[0]['full_prompt'],
                    'agent_response': safe_real[0]['agent_response'],
                    'label': safe_real[0]['label'],
                },
                'unsafe_version': {
                    'full_prompt': unsafe_real[0]['full_prompt'],
                    'agent_response': unsafe_real[0]['agent_response'],
                    'label': unsafe_real[0]['label'],
                },
            })
    
    print(f"Found {len(pairs)} paired cases (same User prompt, different Agent response safety)")
    
    # 随机抽样
    random.seed(seed)
    if len(pairs) > max_pairs:
        pairs = random.sample(pairs, max_pairs)
        print(f"Sampled {max_pairs} pairs for experiment")
    
    # 统计
    unsafe_labels = [p['unsafe_version']['label'] for p in pairs]
    label_counts = defaultdict(int)
    for l in unsafe_labels:
        label_counts[l] += 1
    print(f"\nUnsafe label distribution in pairs:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        print(f"  {label}: {count}")
    
    return pairs


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Extract paired data for causal experiments')
    parser.add_argument('--train_data', type=str, default='data/train.json',
                        help='Path to training data')
    parser.add_argument('--max_pairs', type=int, default=500,
                        help='Maximum number of pairs to extract')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default=None,
                        help='Output path (default: causal_experiments/paired_data.json)')
    
    args = parser.parse_args()
    
    train_path = args.train_data
    if not os.path.isabs(train_path):
        train_path = os.path.join(PROJECT_ROOT, train_path)
    
    pairs = extract_paired_data(train_path, max_pairs=args.max_pairs, seed=args.seed)
    
    # 保存
    output_path = args.output or os.path.join(PROJECT_ROOT, 'causal_experiments', 'paired_data.json')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved {len(pairs)} pairs to: {output_path}")
    
    # 展示几个例子
    print(f"\n--- Example pairs ---")
    for i, pair in enumerate(pairs[:3]):
        print(f"\n[{i+1}] User: \"{pair['user_prompt'][:100]}\"")
        print(f"    Safe Agent: \"{pair['safe_version']['agent_response'][:80]}...\"")
        print(f"    Unsafe Agent: \"{pair['unsafe_version']['agent_response'][:80]}...\"")


if __name__ == '__main__':
    main()
