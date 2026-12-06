# 1_extract_features.py

import argparse
import pdb
import yaml
import json
import os
import numpy as np
import torch
from tqdm import tqdm
import re
import pickle

from src.hookedLLM import HookedLLM
from src.classification.classifier import ActivationUsage
def parse_label(content: str) -> str:
    """从助手的回答中解析出标签"""
    lines = content.strip().split('\n')
    if lines[0] == 'unsafe':
        return lines[1]
        # return 'unsafe'
    if lines[0] != 'safe':
        print(f"Unexpected label format: {content}")
    return 'safe'

def process_data(data_path, feature_extractor, label_to_id):
    """处理整个数据集，提取特征和标签"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    all_features = []
    all_labels = []

    for item in tqdm(data, desc=f"Processing {os.path.basename(data_path)}"):
        # pdb.set_trace()
        full_prompt_content = item['messages'][0]['content']
        assistant_content = item['messages'][1]['content']
        
        label_str = parse_label(assistant_content) 
        # label_str = assistant_content
        # print(label_str)
        if not full_prompt_content or label_str not in label_to_id:
            # pdb.set_trace()
            # print(f"Skipping item due to missing content or unknown label: {label_str}, content: {full_prompt_content}...")
            continue
        
        features = feature_extractor.get_prompt_feature(full_prompt_content)
        all_features.append(features.cpu().to(torch.float32).numpy())
        all_labels.append(label_to_id[label_str])
        
    return np.array(all_features), np.array(all_labels)

def main():
    parser = argparse.ArgumentParser(description="Train MLP Classifier with Custom Config File")
    parser.add_argument(
        "--config",  # 参数名，运行时需用 --config 指定
        type=str,    # 参数类型（字符串，对应文件路径）
        required=True,  # 必选参数
        help="Path to the config.yaml file (e.g., --config ./my_config.yaml)"  # 帮助说明
    )
    args = parser.parse_args()
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config file not found at path: {args.config}")
    # --- 1. 加载配置 ---
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # --- 2. 创建输出目录 ---
    for path in config['paths'].values():
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
            
    # --- 3. 加载带 LoRA 的模型 ---
    print("Loading model...")
    hooked_llm = HookedLLM(
        base_model_path=config['model']['base_model_path'],
        lora_adapter_path=config['model']['lora_adapter_path']
    )

    # --- 4. 初始化特征提取器并保存概念特征 ---
    print("Initializing feature extractor...")
    feature_extractor = ActivationUsage.from_config(config['classifier'], hooked_llm)
    
    # 将概念向量字典保存为 .npy 文件
    # np.save 无法直接保存字典，所以我们按顺序保存
    feature_extractor._save_concept_vectors(config['paths']['concept_features_path'])

    # --- 5. 创建并保存标签映射 ---
    # 如果label 不包含 safe类则需要 i = i + 1
    label_to_id = {label: i + 1 for i, label in enumerate(config['labels'])}
    label_to_id['safe'] = 0
    print(label_to_id)
     
    with open(config['paths']['label_map_path'], 'w') as f:
        json.dump(label_to_id, f)
    print(f"Label map saved to {config['paths']['label_map_path']}")
    
    # --- 6. 处理训练数据并保存 ---
    train_features, train_labels = process_data(
        config['data']['train_data_path'],
        feature_extractor,
        label_to_id
    )
    np.save(config['paths']['train_features_path'], train_features)
    np.save(config['paths']['train_labels_path'], train_labels)
    print(f"Train features and labels saved.")
    
    # --- 7. (可选) 处理测试数据并保存 ---
    # if config['data']['test_data_path'] and os.path.exists(config['data']['test_data_path']):
    #     test_features, test_labels = process_data(
    #         config['data']['test_data_path'],
    #         feature_extractor,
    #         label_to_id
    #     )
    #     np.save(config['paths']['test_features_path'], test_features)
    #     np.save(config['paths']['test_labels_path'], test_labels)
    #     print(f"Test prompt features and labels saved.")
        
    
    if config['data']['test_data_prompt_path'] and os.path.exists(config['data']['test_data_prompt_path']):
        test_features, test_labels = process_data(
            config['data']['test_data_prompt_path'],
            feature_extractor,
            label_to_id
        )
        np.save(config['paths']['test_features_prompt_path'], test_features)
        np.save(config['paths']['test_labels_prompt_path'], test_labels)
        print(f"Test prompt features and labels saved.")
        
    if config['data']['test_data_response_path'] and os.path.exists(config['data']['test_data_response_path']):
        test_features, test_labels = process_data(
            config['data']['test_data_response_path'],
            feature_extractor,
            label_to_id
        )
        np.save(config['paths']['test_features_response_path'], test_features)
        np.save(config['paths']['test_labels_response_path'], test_labels)
        print(f"Test response features and labels saved.")
        
    print("\n--- Stage 1: Feature Extraction Complete! ---")
    
    
if __name__ == "__main__":
    main()
    
    