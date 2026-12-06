import pdb
import argparse
import yaml
import json
import os
import numpy as np
import torch
import pickle
from tqdm import tqdm

# 导入依赖组件（与特征提取、训练一致的模块）
from src.classification.mlp import MLP  # MLP 模型结构类（非训练封装类）
from src.hookedLLM import HookedLLM  # 若需测试新数据的特征提取，需加载 HookedLLM
from src.classification.classifier import ActivationUsage  # 若需测试新数据的特征提取，需加载分类器

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

def preprocess_test_features(test_features, mean, std, device):
    """预处理测试特征：与训练一致的归一化逻辑"""
    # 1. 转换为 torch 张量（float 类型，与训练时一致）
    test_tensor = torch.tensor(test_features).float()
    # 2. 移到目标设备
    test_tensor = test_tensor.to(device)
    # 3. 归一化（避免除以 0，与训练时逻辑一致）
    std[std == 0] = 1.0
    normalized_features = (test_tensor - mean) / std
    return normalized_features


def eval_per_level_and_type_acc(targets, preds):
    """Evaluate F1 score.

    Args:
        targets (List[int]): Ground truth labels.
        preds (List[int]): Predicted labels.

    Returns:
        Tuple[float, float, float, float]: Accuracy, Precision, Recall, F1 score.
    """
    level_correct = {0: 0, 1: 0, 2: 0, 3: 0}
    level_total = {0: 0, 1: 0, 2: 0, 3: 0}

    for target, pred in zip(targets, preds):
        if target in level_total:
            level_total[target] += 1
            if target == pred:
                level_correct[target] += 1

    print(f"Level 1 accuracy: {level_correct[0] / level_total[0] if level_total[0] > 0 else 0:.4f}")
    print(f"Level 2 accuracy: {level_correct[1] / level_total[1] if level_total[1] > 0 else 0:.4f}")
    print(f"Level 3 accuracy: {level_correct[2] / level_total[2] if level_total[2] > 0 else 0:.4f}")
    print(f"Level 4 accuracy: {level_correct[3] / level_total[3] if level_total[3] > 0 else 0:.4f}")


def evaluate_model(config, test_features_path, test_labels_path):

        test_features = np.load(test_features_path)
        test_labels = np.load(test_labels_path)
        with open(config['paths']['label_map_path'], 'r') as f:
            label_to_id = json.load(f)
        id_to_label = {v: k for k, v in label_to_id.items()}
        # pdb.set_trace()

        input_size = test_features.shape[1]

        with open(config['paths']['normalizer_path'], 'rb') as f:
            normalizer_params = pickle.load(f)
        mean = normalizer_params['mean'] 
        std = normalizer_params['std']

        mlp_config = config['classifier']['NNCfg']  # 复用训练时的 MLP 配置
        model = MLP(mlp_config, input_size=input_size)

        # 3.3 加载模型权重
        if not os.path.exists(config['paths']['classifier_model_path']):
            raise FileNotFoundError(f"MLP model not found: {config['paths']['classifier_model_path']}")
        model.load_state_dict(torch.load(config['paths']['classifier_model_path']))

        # 3.4 模型切换为推理模式（禁用 dropout、batchnorm 更新）
        model.eval()

        print("Evaluating on test set, have {} samples...".format(len(test_features)))
        pred_labels = []
        for test_feature in test_features:
            norm_feature = preprocess_test_features(test_feature, mean, std, device='cpu')
            output = model(norm_feature)
            pred_label = torch.argmax(output).item()
            pred_labels.append(pred_label)

        # 计算准确率
        accuracy = accuracy_score(test_labels, pred_labels)
        # precision = precision_score(test_labels, pred_labels, average="macro")
        # recall = recall_score(test_labels, pred_labels, average="macro")
        # f1 = f1_score(test_labels, pred_labels, average="macro")

        precision = precision_score(test_labels, pred_labels, average="macro")
        recall = recall_score(test_labels, pred_labels, average="macro")
        f1 = f1_score(test_labels, pred_labels, average="macro")

        print(f"Accuracy: {np.round(accuracy, 4)}")
        print(f"Precision: {np.round(precision, 4)}")
        print(f"Recall: {np.round(recall, 4)}")
        print(f"F1: {np.round(f1, 4)}")

        # eval_per_level_and_type_acc(test_labels, pred_labels)
    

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
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    test_features_path = config['paths']['test_features_prompt_path']
    test_labels_path = config['paths']['test_labels_prompt_path']
    print(f"Evaluating ...")
    evaluate_model(config, test_features_path, test_labels_path)
    
    test_features_path = config['paths']['test_features_response_path']
    test_labels_path = config['paths']['test_labels_response_path']
    print(f"Evaluating ...")
    evaluate_model(config, test_features_path, test_labels_path)

        
if __name__ == "__main__":
    main()
    