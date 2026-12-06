import copy
from datetime import datetime
import os
import pdb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset
from torchmetrics.classification import Accuracy, Precision, Recall, F1Score
import argparse
from torch.utils.data.dataloader import _collate_fn_t, _worker_init_fn_t
import yaml

import numpy as np

from tqdm import tqdm

class ExpData():
    """
    This is the dataset class for the features extracted from the hooked LLM, for experiment.
    Given the parent folder of the dataset, this class will load the data according to the preset structure.
    The structure of the data is specified as:
    ./features.npy
    ./labels.npy
    """
    def __init__(self, data_path: str):
        self.features = torch.tensor(np.load(f'{data_path}/features.npy'))
        self.labels = torch.tensor(np.load(f'{data_path}/labels.npy'))

class MLP(nn.Module):
    def __init__(self, config, input_size: int):
        super(MLP, self).__init__()
        layers = []
        for layer_config in config['model']['layers']:
            if layer_config['type'] == 'Linear':
                layers.append(nn.Linear(layer_config['input_size'], layer_config['output_size']))
            elif layer_config['type'] == 'ReLU':
                layers.append(nn.ReLU())
            elif layer_config['type'] == 'Sigmoid':
                layers.append(nn.Sigmoid())
            elif layer_config['type'] == 'LayerNorm':
                layers.append(nn.LayerNorm(layer_config['normalized_shape']))
            elif layer_config['type'] == 'Dropout':
                layers.append(nn.Dropout(p=layer_config['p']))
            # Add more layer types as needed
        # add implicit first linear layer
        layers = [nn.Linear(input_size, config['model']['layers'][0]['input_size']), nn.ReLU()] + layers
        # initialize weights
        for layer in layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.layers(x)
    

class MLPClassifier:
    def __init__(self, config, train_features: torch.Tensor, train_labels: torch.Tensor) -> None:
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        val_split = config['training'].get('val_split', 0.1)  # 从配置文件读取比例，默认10%
        total_size = len(train_features)
        val_size = int(total_size * val_split)
        train_size = total_size - val_size
        
        # 随机打乱并划分
        indices = torch.randperm(total_size)
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        
        self.train_features = train_features[train_indices]
        self.train_labels = train_labels[train_indices]
        self.val_features = train_features[val_indices]  # 初始化验证集特征
        self.val_labels = train_labels[val_indices]      # 初始化验证集标签


        # 1. 从标签中推断类别总数
        # torch.unique 会返回所有不重复的标签值
        self.num_classes = self.config['num_classes']
        if self.num_classes < 2:
            raise ValueError(f"Detected only {self.num_classes} class. Need at least 2 for classification.")
        print(f"Auto-detected {self.num_classes} classes from training labels.")
        

        # 2. 创建配置的深拷贝，以避免修改原始传入的 config 对象
        mlp_config = copy.deepcopy(config)

        # 3. 找到最后一层 Linear 并动态设置其 output_size
        # 我们从后往前遍历，找到第一个（也就是最后一个）Linear 层
        last_linear_idx = -1
        for i in range(len(mlp_config['model']['layers']) - 1, -1, -1):
            if mlp_config['model']['layers'][i]['type'] == 'Linear':
                last_linear_idx = i
                break
        
        if last_linear_idx == -1:
            raise ValueError("Could not find a final 'Linear' layer in the MLP config to set the number of classes.")

        # 4. 更新该层的 output_size
        mlp_config['model']['layers'][last_linear_idx]['output_size'] = self.num_classes
        print(f"Dynamically set the output size of the final Linear layer to {self.num_classes}.")

        # ... 数据归一化部分保持不变 ...
        self.mean = self.train_features.mean(dim=0)
        self.std = self.train_features.std(dim=0)
        # 防止 std 为 0
        self.std[self.std == 0] = 1.0
        self.train_features = (self.train_features - self.mean) / self.std
        self.val_features = (self.val_features - self.mean) / self.std
        print("归一化后 train_features 形状:", self.train_features.shape)  # 应仍为 (38466, 9)
        print("train_labels 形状:", self.train_labels.shape)  # 应仍为 (38466,)

        # ... 类别权重计算部分保持不变，对多类别同样有效 ...
        class_counts = train_labels.long().bincount()
        self.class_weights = 1 / class_counts.float()
        self.class_weights /= self.class_weights.sum()
        print(f'Class weights: {self.class_weights}')

        self.input_size = train_features.shape[1]
        self.model = MLP(mlp_config, self.input_size)
        
        if self.num_classes == 2:
            self.accuracy_metric = Accuracy(task='binary').to(self.device)
            self.precision_metric = Precision(task='binary').to(self.device)
            self.recall_metric = Recall(task='binary').to(self.device)
            self.f1_metric = F1Score(task='binary').to(self.device)
        else:
            avg_strategy = 'macro'
            self.accuracy_metric = Accuracy(task='multiclass', num_classes=self.num_classes).to(self.device)
            self.precision_metric = Precision(task='multiclass', num_classes=self.num_classes, average=avg_strategy).to(self.device)
            self.recall_metric = Recall(task='multiclass', num_classes=self.num_classes, average=avg_strategy).to(self.device)
            self.f1_metric = F1Score(task='multiclass', num_classes=self.num_classes, average=avg_strategy).to(self.device)
                                 
        self.train_model()

    def train_model(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
        self.device = device
        print(f"Training on device: {device}...")
        self.model.to(device)

        # Prepare data loaders
        train_dataset = TensorDataset(self.train_features, self.train_labels)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['training']['batch_size'], 
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        # Prepare optimizer and loss function
        optimizer = optim.Adam(self.model.parameters(), lr=self.config['training']['learning_rate'], weight_decay=self.config['training']['weight_decay'])
        penalty_cfg = self.config['training'].get('misclassification_penalty', {})
        penalty_enabled = penalty_cfg.get('enabled', False)
        penalty_weight = penalty_cfg.get('weight', 1.0) # Defaults to 1.0 (no effect)

        if penalty_enabled:
            print(f"Misclassification penalty ENABLED. Weight for (pred=0, true!=0) errors: {penalty_weight}")
            # To apply custom weights, we need the loss for each sample, so we set reduction='none'
            criterion = nn.CrossEntropyLoss(weight=self.class_weights.to(device), reduction='none')
        
        else:
            print("Misclassification penalty DISABLED.")
            # Standard criterion with automatic averaging
            criterion = nn.CrossEntropyLoss(weight=self.class_weights.to(device))
        
        # lr scheduler
        scheduler_cfg = self.config['training'].get('lr_scheduler', {})
        scheduler_enabled = scheduler_cfg.get('enabled', False)
        if scheduler_enabled:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',  # 监控 val_loss，所以是 'min'
                factor=scheduler_cfg.get('factor', 0.1), # 学习率衰减系数
                patience=scheduler_cfg.get('patience', 10), # 容忍多少个epoch不下降
            )
            print("Learning rate scheduler (ReduceLROnPlateau) is enabled.")
        
        # Early stopping variables
        early_stopping_cfg = self.config['training'].get('early_stopping', {})
        early_stopping_enabled = early_stopping_cfg.get('enabled', False)
        patience = early_stopping_cfg.get('patience', 10)
        min_delta = early_stopping_cfg.get('min_delta', 0)
        
        best_val_loss = float('inf')
        epochs_no_improve = 0
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        best_model_path = f"best_mlp_model_{timestamp}.pth"

        print("\n--- Starting Training ---")
        for epoch_id in range(self.config['training']['epochs']):
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch_id+1}/{self.config['training']['epochs']} (Train)")
            
            # --- Training Phase ---
            self.model.train()
            total_train_loss = 0
            total_train_correct = 0
            
            for inputs, labels in train_pbar:
                # pdb.set_trace()
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                preds = torch.argmax(outputs, dim=1)
                
                # Apply the penalty if it's enabled
                if penalty_enabled:
                    with torch.no_grad():
                        # Create a boolean mask to identify the specific errors we want to penalize:
                        is_misclassified = (preds == 0) & (labels != 0)
                        sample_weights = torch.ones_like(labels, dtype=torch.float32)
                        sample_weights[is_misclassified] = penalty_weight
                    loss = (loss * sample_weights).mean()
                        
                loss.backward()
                optimizer.step()
                
                total_train_loss += loss.item()
                total_train_correct += (preds == labels).sum().item()
                
                current_batch_loss = loss.item()
                current_batch_acc = (preds == labels).float().mean().item()
                train_pbar.set_postfix({
                    "batch_loss": f"{current_batch_loss:.4f}",
                    "batch_acc": f"{current_batch_acc:.2%}"
                })

            avg_train_loss = total_train_loss / len(train_loader)
            train_accuracy = total_train_correct / len(self.train_features)
            train_pbar.close()

            # --- Validation Phase ---
            self.model.eval()
            total_val_loss = 0
            total_val_correct = 0
            with torch.no_grad():
                val_inputs, val_labels = self.val_features.to(device), self.val_labels.to(device)
                val_outputs = self.model(val_inputs)
                per_sample_losses = criterion(val_outputs, val_labels)
                total_val_loss = per_sample_losses.mean().item()
                val_preds = torch.argmax(val_outputs, dim=1)
                total_val_correct = (val_preds == val_labels).sum().item()
            
            val_accuracy = total_val_correct / len(self.val_features)
            
            if scheduler_enabled:
                scheduler.step(total_val_loss)
            
            # --- Print Logs ---
            print(
                f"Epoch {epoch_id+1:03d}/{self.config['training']['epochs']} | "
                f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy*100:.2f}% | "
                f"Val Loss: {total_val_loss:.4f} | Val Acc: {val_accuracy*100:.2f}%"
            )

            # --- Early Stopping Logic ---
            if early_stopping_enabled:
                if best_val_loss - total_val_loss > min_delta:
                    best_val_loss = total_val_loss
                    epochs_no_improve = 0
                    # Save the best model state
                    torch.save(self.model.state_dict(), best_model_path)
                else:
                    epochs_no_improve += 1
                
                if epochs_no_improve >= patience:
                    print(f"\nEarly stopping triggered! Validation loss did not improve for {patience} epochs.")
                    break
        
        print("--- Finished Training ---")

        # Load the best performing model weights
        if early_stopping_enabled and os.path.exists(best_model_path):
            print(f"Loading best model (Val Loss: {best_val_loss:.4f})")
            self.model.load_state_dict(torch.load(best_model_path))
            os.remove(best_model_path) # Clean up temporary file

    def evaluate(self, test_features: torch.Tensor, test_labels: torch.Tensor):
        """
        在给定的测试集上评估模型，并返回准确率、精确率、召回率和F1分数。
        这个函数现在会正确地在整个数据集上累积和计算指标。
        """
        print("\n--- Starting Evaluation ---")
        self.model.to(self.device)
        self.model.eval()

        # 1. 为测试数据创建一个 DataLoader，以批处理方式进行评估，防止内存溢出
        test_dataset = TensorDataset(test_features, test_labels)
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.config['training']['batch_size'] * 2, # 评估时可用更大batch
            shuffle=False
        )

        # 2. 在开始评估前，重置所有指标的状态
        self.accuracy_metric.reset()
        self.precision_metric.reset()
        self.recall_metric.reset()
        self.f1_metric.reset()

        with torch.no_grad():
            # 3. 遍历测试数据的所有批次
            for features, labels in tqdm(test_loader, desc="Evaluating"):
                # 使用训练集的均值和标准差对测试数据进行归一化
                features = (features.to(self.device) - self.mean.to(self.device)) / self.std.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(features)
                predictions = torch.argmax(outputs, dim=1)

                # 4. 在每个批次上更新指标的状态（累积TP, FP, TN, FN）
                self.accuracy_metric.update(predictions, labels)
                self.precision_metric.update(predictions, labels)
                self.recall_metric.update(predictions, labels)
                self.f1_metric.update(predictions, labels)

        # 5. 在所有批次处理完毕后，计算最终的、在整个数据集上的指标
        accuracy = self.accuracy_metric.compute()
        precision = self.precision_metric.compute()
        recall = self.recall_metric.compute()
        f1 = self.f1_metric.compute()

        print(f"Evaluation Results: "
              f"Accuracy={accuracy.item():.4f}, "
              f"Precision={precision.item():.4f}, "
              f"Recall={recall.item():.4f}, "
              f"F1-Score={f1.item():.4f}")

        return accuracy.item(), precision.item(), recall.item(), f1.item()

    def score(self, features: torch.Tensor):
        # ... 这个方法保持不变，它返回原始 logits ...
        features = (features.to(self.device) - self.mean.to(self.device)) / self.std.to(self.device)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(features)
        return outputs