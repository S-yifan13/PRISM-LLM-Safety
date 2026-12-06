# 2_train_mlp.py

import argparse
import os
import yaml
import numpy as np
import torch
import pickle
from src.classification.mlp import MLPClassifier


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
    
    # --- 2. 加载预处理好的特征和标签 ---
    print("Loading features and labels...")
    train_features = torch.tensor(np.load(config['paths']['train_features_path'])).float()
    train_labels = torch.tensor(np.load(config['paths']['train_labels_path'])).long()
    print(f"train_features shape: {train_features.shape}")
    print(f"train_labels shape: {train_labels.shape}")
    print(f"Loaded {len(train_features)} training samples.")
    unique_labels, label_counts = np.unique(train_labels, return_counts=True)
    total_count = len(train_labels)
    label_distribution = label_counts / total_count
    for label, count, dist in zip(unique_labels, label_counts, label_distribution):
        print(f"标签 {label} 出现的次数: {count}, 分布比例: {dist * 100:.2f}%")
    
    # --- 3. 训练 MLP 分类器 ---
    print("Training MLP classifier...")
    classifier = MLPClassifier(
        config['classifier']['NNCfg'],
        train_features,
        train_labels
    )
    
    # --- 4. 保存训练好的模型和归一化参数 ---
    # 保存模型状态字典
    torch.save(classifier.model.state_dict(), config['paths']['classifier_model_path'])
    print(f"Trained MLP model saved to {config['paths']['classifier_model_path']}")
    
    # 保存用于推理的归一化参数（均值和标准差）
    normalizer_params = {
        'mean': classifier.mean,
        'std': classifier.std
    }
    with open(config['paths']['normalizer_path'], 'wb') as f:
        pickle.dump(normalizer_params, f)
    print(f"Normalizer parameters saved to {config['paths']['normalizer_path']}")
    
    # # --- 5. (可选) 在测试集上评估 ---
    # test_features_path = config['paths']['test_features_path']
    # test_labels_path = config['paths']['test_labels_path']
    # if os.path.exists(test_features_path) and os.path.exists(test_labels_path):
    #     print("Evaluating on prompt test set...")
    #     test_features = torch.tensor(np.load(test_features_path)).float()
    #     test_labels = torch.tensor(np.load(test_labels_path)).long()
        
    #     accuracy, precision, recall, f1 = classifier.evaluate(test_features, test_labels)
    #     print(f"Prompt Test Set Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    test_features_prompt_path = config['paths']['test_features_prompt_path']
    test_labels_prompt_path = config['paths']['test_labels_prompt_path']
    if os.path.exists(test_features_prompt_path) and os.path.exists(test_labels_prompt_path):
        print("Evaluating on prompt test set...")
        test_features = torch.tensor(np.load(test_features_prompt_path)).float()
        test_labels = torch.tensor(np.load(test_labels_prompt_path)).long()
        
        accuracy, precision, recall, f1 = classifier.evaluate(test_features, test_labels)
        print(f"Prompt Test Set Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    test_features_response_path = config['paths']['test_features_response_path']
    test_labels_response_path = config['paths']['test_labels_response_path']
    if os.path.exists(test_features_response_path) and os.path.exists(test_labels_response_path):
        print("Evaluating on response test set...")
        test_features = torch.tensor(np.load(test_features_response_path)).float()
        test_labels = torch.tensor(np.load(test_labels_response_path)).long()
        
        accuracy, precision, recall, f1 = classifier.evaluate(test_features, test_labels) 
        print(f"Response Test Set Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")       

    print("\n--- Stage 2: MLP Training Complete! ---")
    
if __name__ == "__main__":
    main()