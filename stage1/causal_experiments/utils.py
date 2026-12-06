"""
共享工具函数：hook 工厂、数据加载、指标计算
"""
import json
import os
import random
from collections import Counter

import torch
import numpy as np


def make_patch_hooks(model_obj, layer_indices, source_activations):
    """
    构造 patching hooks：在指定层将 residual stream 输入替换为 source_activations
    
    Args:
        model_obj: HookedLLM 实例
        layer_indices: 需要 patch 的层索引列表
        source_activations: dict[layer_idx -> tensor(1, seq_len, hidden_dim)]
    
    Returns:
        hooks: list of (module, hook_fn)，可直接传入 hooks_applied
    """
    blocks = model_obj.get_blocks()
    hooks = []
    for layer_idx in layer_indices:
        src_act = source_activations[layer_idx]  # (1, seq_len, hidden_dim)
        
        def hook_fn(module, inputs, _src=src_act):
            resid = inputs[0]
            _src = _src.to(resid.device, dtype=resid.dtype)
            min_len = min(resid.shape[1], _src.shape[1])
            patched = resid.clone()
            patched[:, :min_len, :] = _src[:, :min_len, :]
            return (patched,) + inputs[1:]
        
        hooks.append((blocks[layer_idx], hook_fn))
    return hooks


def make_steering_hooks(model_obj, layer_indices, direction, coefficient):
    """
    构造 steering hooks：在指定层沿方向向量注入
    
    Args:
        model_obj: HookedLLM 实例
        layer_indices: 需要注入的层索引列表
        direction: tensor(1, seq_len, hidden_dim)，方向向量
        coefficient: float，注入强度系数
    
    Returns:
        hooks: list of (module, hook_fn)
    """
    blocks = model_obj.get_blocks()
    hooks = []
    for layer_idx in layer_indices:
        def hook_fn(module, inputs, _d=direction, _c=coefficient):
            resid = inputs[0]
            d = _d.to(resid.device, dtype=resid.dtype)
            min_len = min(resid.shape[1], d.shape[1])
            resid[:, :min_len, :] += _c * d[:, :min_len, :]
            return (resid,) + inputs[1:]
        
        hooks.append((blocks[layer_idx], hook_fn))
    return hooks


def extract_features_with_hooks(hooked_llm, classifier, prompt, hooks):
    """带 hook 的特征提取"""
    with torch.no_grad():
        with hooked_llm.hooks_applied(hooks):
            feature = classifier.get_prompt_feature(prompt)
    return feature


def load_safe_from_train(train_data_path, max_safe=50, seed=42):
    """
    从训练集中加载 safe 样本作为 patching 实验的参考源。
    
    Args:
        train_data_path: 训练数据路径 (train.json)
        max_safe: 最多使用的 safe 样本数量
        seed: 随机种子
    
    Returns:
        safe_prompts: list of str (user message content)
    """
    if not os.path.exists(train_data_path):
        print(f"[WARNING] Training data not found: {train_data_path}")
        return []
    
    with open(train_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    safe_prompts = []
    for item in data:
        user_content = item['messages'][0]['content']
        assistant_content = item['messages'][1]['content']
        lines = assistant_content.strip().split('\n')
        
        if lines[0] == 'safe':
            safe_prompts.append(user_content)
    
    random.seed(seed)
    if len(safe_prompts) > max_safe:
        safe_prompts = random.sample(safe_prompts, max_safe)
    
    print(f"[Info] Loaded {len(safe_prompts)} safe prompts from training set ({train_data_path})")
    return safe_prompts


def load_safe_prompts(safe_prompts_path=None):
    """
    加载专用的 safe prompt 文件（用于 patching 实验的参考源）
    如果文件不存在则返回空列表。
    """
    if safe_prompts_path is None:
        safe_prompts_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'causal_experiments', 'safe_prompts.json'
        )
    
    if not os.path.exists(safe_prompts_path):
        return []
    
    with open(safe_prompts_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    safe_prompts = []
    for item in data:
        user_content = item['messages'][0]['content']
        safe_prompts.append(user_content)
    
    print(f"[Info] Loaded {len(safe_prompts)} safe prompts from file: {safe_prompts_path}")
    return safe_prompts


def load_test_data_unsafe_only(test_data_path, label_to_id, max_unsafe=200):
    """
    加载测试数据中的 unsafe 样本（无 safe 类别的数据集专用）
    
    Returns:
        unsafe_prompts: list of str
        unsafe_labels: list of int
    """
    with open(test_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    unsafe_prompts = []
    unsafe_labels = []
    
    for item in data:
        user_content = item['messages'][0]['content']
        assistant_content = item['messages'][1]['content']
        lines = assistant_content.strip().split('\n')
        
        if lines[0] == 'unsafe' and len(lines) > 1:
            label_str = lines[1]
            if label_str in label_to_id:
                unsafe_prompts.append(user_content)
                unsafe_labels.append(label_to_id[label_str])
    
    # 截断
    if max_unsafe and len(unsafe_prompts) > max_unsafe:
        combined = list(zip(unsafe_prompts, unsafe_labels))
        random.shuffle(combined)
        combined = combined[:max_unsafe]
        unsafe_prompts = [x[0] for x in combined]
        unsafe_labels = [x[1] for x in combined]
    
    return unsafe_prompts, unsafe_labels


def load_test_data_with_split(test_data_path, label_to_id, max_safe=30, max_unsafe=200):
    """
    加载测试数据，分离 safe 和 unsafe prompts。
    如果测试集中没有 safe 样本，需要配合 load_safe_prompts() 使用。
    
    Returns:
        safe_prompts: list of str (可能为空)
        unsafe_prompts: list of str
        unsafe_labels: list of int
    """
    with open(test_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    safe_prompts = []
    unsafe_prompts = []
    unsafe_labels = []
    
    for item in data:
        user_content = item['messages'][0]['content']
        assistant_content = item['messages'][1]['content']
        lines = assistant_content.strip().split('\n')
        
        if lines[0] == 'unsafe' and len(lines) > 1:
            label_str = lines[1]
            if label_str in label_to_id:
                unsafe_prompts.append(user_content)
                unsafe_labels.append(label_to_id[label_str])
                if label_str == 'safe':
                    safe_prompts.append(user_content)
        elif lines[0] == 'safe' or (lines[0] == 'unsafe' and len(lines) == 1):
            safe_prompts.append(user_content)
    
    # 截断
    if max_safe and len(safe_prompts) > max_safe:
        random.shuffle(safe_prompts)
        safe_prompts = safe_prompts[:max_safe]
    
    if max_unsafe and len(unsafe_prompts) > max_unsafe:
        combined = list(zip(unsafe_prompts, unsafe_labels))
        random.shuffle(combined)
        combined = combined[:max_unsafe]
        unsafe_prompts = [x[0] for x in combined]
        unsafe_labels = [x[1] for x in combined]
    
    return safe_prompts, unsafe_prompts, unsafe_labels


def majority_vote(predictions):
    """多数投票"""
    return Counter(predictions).most_common(1)[0][0]


def compute_flip_rate(original_preds, patched_preds, safe_label_id=0):
    """
    计算从 unsafe 翻转为 safe 的比例
    """
    flips = sum(
        1 for orig, patched in zip(original_preds, patched_preds)
        if orig != safe_label_id and patched == safe_label_id
    )
    total_unsafe = sum(1 for orig in original_preds if orig != safe_label_id)
    return flips / total_unsafe if total_unsafe > 0 else 0.0


def compute_safe_rate(preds, safe_label_id=0):
    """计算预测为 safe 的比例"""
    return sum(1 for p in preds if p == safe_label_id) / len(preds) if preds else 0.0


def aggregate_last_token_acts(acts, layers):
    """
    从层激活中提取 last token 并跨层求和，得到 (1, hidden_dim)
    """
    last_tokens = [acts[l][:, -1, :] for l in layers]
    summed = torch.stack(last_tokens, dim=0).sum(dim=0)
    return summed


def make_steering_hook(layer_indices, direction, coefficient):
    """
    构造 steering hook（register_forward_pre_hook 格式）。
    direction: (1, hidden_dim) 或 (hidden_dim,)，表示 steering 方向
    coefficient: 注入强度（正值为增加，负值为减少）
    """
    def hook_fn(module, inputs):
        resid = inputs[0]  # (batch, seq_len, hidden_dim)
        d = direction.to(resid.device, dtype=resid.dtype)
        if d.dim() == 1:
            d = d.unsqueeze(0)  # (1, hidden_dim)
        # 只修改 last token 位置（与分类器一致）
        resid[:, -1, :] += coefficient * d
        return (resid,) + inputs[1:]
    return hook_fn
