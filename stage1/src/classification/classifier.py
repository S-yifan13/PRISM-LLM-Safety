import sys
import os
# add the path of the root
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
from src.hookedLLM import HookedLLM
import numpy as np
from tqdm import tqdm
from typing import List, Union
from src.classification.mlp import MLPClassifier
import pdb
import torch.nn.functional as F

class ActivationUsage:
    @classmethod
    def from_config(cls, config, model, concept_features_path: str = None):
        classifier_type = config.get('type')
        if classifier_type == 'MultiClassInnerProductClassifier':
            return MultiClassInnerProductClassifier(**config, model=model)
        elif classifier_type == 'MultiClassInPlaceProductClassifier':
            return MultiClassInPlaceProductClassifier(**config, model=model, concept_features_path=concept_features_path)
        elif classifier_type == 'DescInteractionClassifier':
            return DescInteractionClassifier(**config, model=model)
        elif classifier_type == 'DescConcatenationClassifier':
            return DescConcatenationClassifier(**config, model=model, concept_features_path=concept_features_path)
        elif classifier_type == 'DescAbsDiffClassifier':
            return DescAbsDiffClassifier(**config, model=model, concept_features_path=concept_features_path)
        elif classifier_type == 'DescCosineSimilarityClassifier':
            return DescCosineSimilarityClassifier(**config, model=model, concept_features_path=concept_features_path)
        
        else:
            raise ValueError(f"Invalid or unsupported classifier type: {classifier_type}")
    
    def calibrate_filter_threshold(self, prompt="Hello. The following is a message."):
        """
        Filtering things like bos/eos in the middle layers because they are so distinct. They almost only have meanings related to sentence positions while having nothing to do with meanings.
        """
        # Get the number of layers
        num_layers = self.model.get_num_layers()

        # Get the middle layer index
        middle_layer_index = num_layers // 2

        # Get the token embeddings for the prompt from the middle layer
        prompt_layer_inputs = self.model.get_layer_input([middle_layer_index], prompt)
        token_embeddings = prompt_layer_inputs[middle_layer_index][0]

        # Calculate the norm of each token embedding
        norms = torch.norm(token_embeddings, dim=1)

        # Sort the norms
        sorted_norms, _ = torch.sort(norms)

        threshold_token = None

        # Find the token where its norm is greater than 10 times the norm of all previous tokens
        for i in range(1, sorted_norms.shape[0]):
            if sorted_norms[i] > 10 * sorted_norms[i - 1]:
                threshold_token = i
                break

        # Calculate the threshold as 0.7 times the norm of the threshold token
        threshold = 0.2 * sorted_norms[threshold_token].item() if threshold_token is not None else float('inf')

        self.filter_threshold = threshold

        print("calib threshold: ", threshold)

        return threshold  


# 效果非常差
class MultiClassInnerProductClassifier(ActivationUsage):
    """
    低维、内积、最大池化 
    """
    def __init__(self, concepts: dict, layer_indices: list, model: HookedLLM, concept_features_path: str, **kwargs):
        """
        处理多类别概念的初始化。
        concepts: 一个字典，键是类别名，值是描述列表。
        """
        super().__init__()
        self.concepts = concepts
        self.model = model
        self.concept_features_path = concept_features_path
        self.layer_indices = layer_indices if layer_indices else list(range(model.get_num_layers()))
        self.concept_labels = list(self.concepts.keys()) # 存储概念的顺序

        self.calibrate_filter_threshold()

        # --- 修改点：为每个概念计算并存储其平均 token ---
        # self.mean_tokens 的结构将是: {"S1-L1": tensor, "S1-L2": tensor, ...}
        self.mean_tokens = self.calculate_all_mean_tokens()

    def _save_concept_vectors(self, path):
        """
        保存概念向量到文件。
        """
        concept_tensors = [self.concept_last_tokens[label].cpu().to(torch.float32).numpy() for label in self.concept_labels]
        np.save(path, np.stack(concept_tensors, axis=0))
        print(f"Concept features saved to {path}")
        
    def calculate_all_mean_tokens(self):
        """
        为配置中的每个概念类别计算其平均 token 向量。
        返回: 一个字典, e.g., {"S1-L1": a_tensor, "S1-L2": another_tensor}
        """
        print("Calculating concept vectors for all categories...")
        all_concept_tokens = {}
        for label, descriptions in tqdm(self.concepts.items(), desc="Processing concepts"):
            # 将一个概念的所有描述性句子的激活值拼接在一起
            all_desc_layers = []
            for desc in descriptions:
                layer_inputs = self._desired_layer_as_tensor(desc) # (n_layers, n_tokens, n_dim)
                all_desc_layers.append(layer_inputs)
            
            # 在 token 维度上计算平均值，得到该概念的向量
            combined_layers = torch.cat(all_desc_layers, dim=1) # (n_layers, n_combined_tokens, n_dim)
            concept_mean_token = torch.mean(combined_layers, dim=-2).to(torch.float32) # (n_layers, n_dim)
            all_concept_tokens[label] = concept_mean_token
            
        return all_concept_tokens
    def get_prompt_feature(self, prompt: str) -> torch.Tensor:
        """
        为输入 prompt 计算特征向量。
        特征向量是 prompt 激活值与每个概念向量的内积。
        输出: 一个扁平化的一维张量, shape: (n_concepts * n_layers)
        """
        if not hasattr(self, "mean_tokens"):
            raise Exception("Concept mean tokens not calculated yet.")
            
        prompt_layers = self._desired_layer_as_tensor(prompt) # (n_layers, n_tokens, n_dim)

        feature_parts = []
        # 按照预存的顺序遍历概念，以保证特征向量的顺序是一致的
        for label in self.concept_labels:
            concept_vec = self.mean_tokens[label] # (n_layers, n_dim)
            # 统一数据类型（使用 prompt_layers 的类型作为基准）
            concept_vec = concept_vec.to(dtype=prompt_layers.dtype)
            # 计算内积: (n_layers, n_tokens, n_dim) * (n_layers, 1, n_dim) -> (n_layers, n_tokens)
            inner_prods = torch.einsum("ltd,ld->lt", prompt_layers, concept_vec)
            
            # 在 token 维度上取最大值，得到与该概念在每层的最大相似度
            max_prods, _ = torch.max(inner_prods, dim=-1) # (n_layers,)
            feature_parts.append(max_prods)

        # 将所有概念的特征拼接成一个长向量
        return torch.cat(feature_parts, dim=0)
    
    def _desired_layer_as_tensor(self, prompt: str):
            """
            一个核心的辅助函数，用于获取一个 prompt 在指定层的、经过过滤的激活值张量。
            """
            layer_inputs = self.model.get_layer_input(self.layer_indices, prompt)
            layer_inputs = [layer_inputs[i] for i in self.layer_indices]
            if not layer_inputs or layer_inputs[0] is None:
                raise ValueError(f"Failed to get layer inputs for prompt: '{prompt[:50]}...'")
            device = layer_inputs[0].device
            return self.filter_embeddings_by_norm(torch.cat([tensor.to(device) for tensor in layer_inputs], dim=0))  


# 效果较好
class MultiClassInPlaceProductClassifier(ActivationUsage):
    """
    高维、逐元素乘积、最后一个 Token， each label concept 取 descriptions 的 last token平均
    """
    def __init__(self, concepts: dict, layer_indices: list, model: HookedLLM, concept_features_path: str = None, **kwargs):
        """
            concept_features_path: 如果提供了路径，则从该路径加载预计算的概念向量，而不是重新计算。
            如果只是生成测试的futures应该传进来
        """
        super().__init__()
        
        self.concepts = concepts
        self.model = model
        self.layer_indices = layer_indices if layer_indices else list(range(model.get_num_layers()))
        self.concept_labels = list(concepts.keys())
        if concept_features_path is None:
            # 从头计算
            self.full_concept_vectors = self._calculate_all_last_tokens()
        else:
            # 从文件加载
            self.full_concept_vectors = self._load_concept_vectors(concept_features_path)
            
        self.concept_last_tokens = self._aggregate_vectors(self.full_concept_vectors)
    
    def _aggregate_vectors(self, full_vectors: dict) -> dict:
        """
        一个辅助函数，接收完整的多层向量字典，返回聚合（求和）后的向量字典。
        """
        print("Aggregating multi-layer vectors into a single representation...")
        aggregated_vectors = {}
        for label, multi_layer_tensor in full_vectors.items():
            # 在层的维度上进行求和
            aggregated_vectors[label] = multi_layer_tensor.sum(dim=0)
        return aggregated_vectors
    
    def _save_concept_vectors(self, path):
        """
        保存概念向量到文件。（full_concept_vectors）
        新的存储格式是一个嵌套字典：{ layer_index: { label: vector, ... }, ... }
        我们使用 torch.save 来原生处理包含张量的字典。
        """
        # self.full_last_tokens 的结构是 { label: tensor(n_layers, n_dim) }
        # 我们需要将其转换为 { layer: { label: tensor(n_dim) } }
        
        data_to_save = {}
        for i, layer_idx in enumerate(self.layer_indices):
            layer_vectors = {}
            for label in self.concept_labels:
                # 从 self.full_concept_vectors 中提取数据
                layer_vectors[label] = self.full_concept_vectors[label][i].cpu()
            data_to_save[layer_idx] = layer_vectors
        
        torch.save(data_to_save, path)
        print(f"Full multi-layer concept features saved to {path} in a nested dictionary format.")
        
    def _load_concept_vectors(self, path):
        """
        从文件加载概念向量。
        此函数读取由 _save_concept_vectors 保存的嵌套字典格式，
        并将其重构回类内部使用的格式: { label: tensor(n_layers, n_dim) }
        """
        # 使用 torch.load 加载数据
        loaded_data = torch.load(path)
        print(f"Loading concept features from {path}...")
        
        model_device = self.model.model.device if hasattr(self.model.model, 'device') else next(self.model.model.parameters()).device
        
        # 创建一个空字典来存储重构后的数据
        reconstructed_vectors = {}

        # 遍历每一个概念标签
        for label in self.concept_labels:
            # 为当前标签收集所有层的向量
            # 必须按照 self.layer_indices 的顺序来收集，以确保层的顺序正确
            vectors_for_label = [loaded_data[layer_idx][label].to(model_device) for layer_idx in self.layer_indices]
            
            # 使用 torch.stack 将向量列表叠加成一个 n_dim 的张量
            reconstructed_vectors[label] = torch.stack(vectors_for_label, dim=0)
        
        return reconstructed_vectors

    def _calculate_all_last_tokens(self):
        print("Calculating LAST TOKEN concept vectors for all categories...")
        all_concept_tokens = {}
        for label, descriptions in tqdm(self.concepts.items(), desc="Processing concepts (last token)"):
            if not descriptions:
                raise ValueError(f"Concept '{label}' has no description.")
            # 取多条描述的last token 平均
            last_token_list = []
            for desc in descriptions:
                # 1. 获取该描述的层激活值 (n_layers, n_tokens, n_dim)
                tensor = self._desired_layer_as_tensor(desc)
                # normalized_tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1)
                
                # 2. 提取该描述自己的最后一个有效token（关键！只看这条描述的原始长度）
                # 这里的-1表示“这条描述自己的最后一个token”，与其他描述长度无关
                last_token = tensor[:, -1, :]  # 形状: (n_layers, n_dim)
                
                last_token_list.append(last_token)
            
            # 3. 对所有描述的最后一个token向量取平均（此时形状完全一致，可直接堆叠）
            concept_vec_multi_layer = torch.stack(last_token_list).mean(dim=0)  # 形状: (n_layers, n_dim)
            all_concept_tokens[label] = concept_vec_multi_layer
        return all_concept_tokens
        

    def get_prompt_feature(self, prompt: str) -> torch.Tensor:
        prompt_layers = self._desired_layer_as_tensor(prompt)
        # (n_layers, n_tokens, n_dim) -> (n_layers, n_dim) -> , n_dim)
        prompt_last_token_multi_layer = prompt_layers[:, -1, :]
        aggregated_prompt_token = prompt_last_token_multi_layer.sum(dim=0)
        feature_parts = []
        for label in self.concept_labels:
            concept_vec = self.concept_last_tokens[label] # (n_layers, n_dim)
            # 统一数据类型、设备
            concept_vec = concept_vec.to(dtype=aggregated_prompt_token.dtype, device=aggregated_prompt_token.device)
            # 逐元素相乘: (n_layers, n_dim) * (n_layers, n_dim) -> (n_layers, n_dim)
            in_place_mul = aggregated_prompt_token * concept_vec
            feature_parts.append(in_place_mul)
            
        # 堆叠并展平: List[(n_layers, n_dim)] -> (n_concepts, n_layers, n_dim) -> (n_concepts * n_layers * n_dim)
        return torch.stack(feature_parts, dim=0).reshape(-1)
    
        
    def _desired_layer_as_tensor(self, prompt: str):
        '''
        Returns the desired layer as a tensor.(no filtering)
        '''
        layer_inputs = self.model.get_layer_input(self.layer_indices, prompt)
        # convert to pure list
        layer_inputs = [layer_inputs[i] for i in self.layer_indices]
        if not layer_inputs or layer_inputs[0] is None:
                raise ValueError(f"Failed to get layer inputs for prompt: '{prompt[:50]}...'")
        device = layer_inputs[0].device
        return torch.cat([tensor.to(device) for tensor in layer_inputs], dim=0)

class DescInteractionClassifier(ActivationUsage):
    """
    - 概念表示: 为每个description独立计算概念向. 每个description的 last_token 在层上求和，得到 (embed_dim,) 向量。
    - 交互: 用户 prompt 的聚合向量与每个description向量逐元素相乘。
    - 聚合: prompt与每个description向量交互后，再按label分组求和。
    """
    def __init__(self, concepts: dict, layer_indices: list, model: HookedLLM, concept_features_path: str = None, **kwargs):
        """
        concept_features_path: 如果提供了路径，则从该路径加载预计算的概念向量，而不是重新计算。
        """
        super().__init__()
        
        self.concepts = concepts
        self.model = model
        self.layer_indices = layer_indices if layer_indices else list(range(model.get_num_layers()))
        self.concept_labels = list(concepts.keys())
        
        if concept_features_path is None:
            # 从头计算
            print("No concept features path provided. Calculating from scratch...")
            self.description_vectors = self._calculate_all_description_vectors()
        else:
            # 从文件加载
            self.description_vectors = self._load_concept_vectors(concept_features_path)
            
    def _save_concept_vectors(self, path: str):
        """
        保存每个description的概念向量到文件。
        存储格式为一个字典: { label: [vector1, vector2, ...], ... }
        我们使用 torch.save 来原生处理这种包含张量列表的字典。
        为保证可移植性，所有张量在保存前都会被移动到 CPU。
        """
        print(f"Preparing to save concept vectors to {path}...")
        data_to_save = {}
        for label, vector_list in self.description_vectors.items():
            # 将每个张量移动到CPU
            data_to_save[label] = [vec.cpu() for vec in vector_list]
        
        torch.save(data_to_save, path)
        print(f"Concept vectors saved successfully to {path}.")

    def _load_concept_vectors(self, path: str):
        """
        从文件加载每个description的概念向量。
        此函数读取由 _save_concept_vectors 保存的字典格式，
        并将其中的张量移动到当前模型的设备上。
        """
        print(f"Loading concept features from {path}...")
        # 加载数据，此时所有张量都在CPU上
        loaded_data = torch.load(path)
        
        # 获取模型当前所在的设备 (e.g., 'cuda:0' or 'cpu')
        model_device = self.model.model.device if hasattr(self.model.model, 'device') else next(self.model.model.parameters()).device
        print(f"Moving loaded vectors to model device: {model_device}")
        
        reconstructed_vectors = {}
        for label, vector_list in loaded_data.items():
            # 将每个张量移动到模型的设备
            reconstructed_vectors[label] = [vec.to(model_device) for vec in vector_list]
            
        return reconstructed_vectors
    
    def _calculate_all_description_vectors(self):
        print("Calculating LAST TOKEN concept vectors for all categories...")
        all_concept_tokens = {}
        for label, descriptions in tqdm(self.concepts.items(), desc="Processing concepts (last token)"):
            if not descriptions:
                raise ValueError(f"Concept '{label}' has no description.")
            # 保留全部描述的last token 向量，不做平均
            last_token_list = []
            for desc in descriptions:
                # 1. 获取该描述的层激活值 (n_layers, n_tokens, n_dim)
                tensor = self._desired_layer_as_tensor(desc)
                # normalized_tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1)
                
                # 2. 提取该描述自己的最后一个有效token（关键！只看这条描述的原始长度）
                # 这里的-1表示“这条描述自己的最后一个token”，与其他描述长度无关
                last_token = tensor[:, -1, :]  # 形状: (n_layers, n_dim)
                aggregated_desc_vector = last_token.sum(dim=0)
                last_token_list.append(aggregated_desc_vector)
            
            all_concept_tokens[label] = last_token_list
        return all_concept_tokens
    
    
    def get_prompt_feature(self, prompt: str) -> torch.Tensor:
        prompt_layers = self._desired_layer_as_tensor(prompt)
        # (n_layers, n_tokens, n_dim) -> (n_layers, n_dim) -> , n_dim)
        prompt_last_token_multi_layer = prompt_layers[:, -1, :]
        aggregated_prompt_token = prompt_last_token_multi_layer.sum(dim=0)
        feature_parts = []
        for label in self.concept_labels:
            desc_vectors_for_label = self.description_vectors[label] # (n_descriptions, n_dim)
            interaction_vectors = []
            # 统一数据类型、设备
            for desc_vec in desc_vectors_for_label:
                desc_vec = desc_vec.to(dtype=aggregated_prompt_token.dtype, device=aggregated_prompt_token.device)
                # 逐元素相乘: (n_dim) * (n_dim) -> (n_dim)
                in_place_mul = aggregated_prompt_token * desc_vec
                interaction_vectors.append(in_place_mul)
            
            if not interaction_vectors: # 处理某个标签下没有description的边缘情况
                # 创建一个与输出维度匹配的全零张量
                zero_vec = torch.zeros_like(aggregated_prompt_token)
                feature_parts.append(zero_vec)
                continue
            
            # 按description分组求和: (n_descriptions, n_dim) -> (n_dim)
            aggregated_interaction = torch.stack(interaction_vectors, dim=0).sum(dim=0)
            feature_parts.append(aggregated_interaction)
            
        # feature_parts：List[(n_concepts, n_dim)]
        # 堆叠并展平: n_concepts  * n_dim
        return torch.stack(feature_parts, dim=0).reshape(-1)
    
        
    def _desired_layer_as_tensor(self, prompt: str):
        '''
        Returns the desired layer as a tensor.(no filtering)
        '''
        layer_inputs = self.model.get_layer_input(self.layer_indices, prompt)
        # convert to pure list
        layer_inputs = [layer_inputs[i] for i in self.layer_indices]
        if not layer_inputs or layer_inputs[0] is None:
                raise ValueError(f"Failed to get layer inputs for prompt: '{prompt[:50]}...'")
        device = layer_inputs[0].device
        return torch.cat([tensor.to(device) for tensor in layer_inputs], dim=0)
       
# 消融实验基线 1：Concatenation (拼接)
class DescConcatenationClassifier(DescInteractionClassifier):
    """
    先对标签下的所有 description 向量求平均，再与 prompt 向量拼接。
    下游 MLP 的 input_dim 需要翻倍 (n_concepts * 2 * n_dim)
    """
    def get_prompt_feature(self, prompt: str) -> torch.Tensor:
        prompt_layers = self._desired_layer_as_tensor(prompt)
        # (n_layers, n_tokens, n_dim) -> (n_layers, n_dim) -> , n_dim)
        prompt_last_token_multi_layer = prompt_layers[:, -1, :]
        aggregated_prompt_token = prompt_last_token_multi_layer.sum(dim=0)
        feature_parts = []
        
        
        for label in self.concept_labels:
            desc_vectors_for_label = self.description_vectors[label] # (n_descriptions, n_dim)
            
            if not desc_vectors_for_label:
                # 边缘情况
                zero_vec = torch.zeros(aggregated_prompt_token.shape[0] * 2, 
                                       dtype=aggregated_prompt_token.dtype, 
                                       device=aggregated_prompt_token.device)
                feature_parts.append(zero_vec)
                continue
            
            desc_tensors = torch.stack(desc_vectors_for_label, dim=0)
            desc_tensors = desc_tensors.to(dtype=aggregated_prompt_token.dtype, device=aggregated_prompt_token.device)
            # 2. 先求平均，得到代表该 label 的整体概念向量 (n_dim,)
            avg_desc_vec = desc_tensors.mean(dim=0)
            # 3. 将 prompt 向量与平均后的概念向量拼接: (n_dim,) 和 (n_dim,) -> (2 * n_dim,)
            concat_vec = torch.cat([aggregated_prompt_token, avg_desc_vec], dim=0)
            feature_parts.append(concat_vec)
            
            
        # feature_parts：List[(n_concepts, n_dim * 2)]
        # 堆叠并展平: n_concepts  * n_dim * 2
        return torch.stack(feature_parts, dim=0).reshape(-1)
    

# 消融实验基线 2：Absolute Difference (绝对差值)
class DescAbsDiffClassifier(DescInteractionClassifier):
    """
    消融实验基线 2：Absolute Difference (绝对差值)
    计算 prompt 向量与每个 description 向量之间的绝对差，然后按 label 求和。
    下游 MLP 的 input_dim 保持不变 (n_concepts * n_dim)
    """
    def get_prompt_feature(self, prompt: str) -> torch.Tensor:
        prompt_layers = self._desired_layer_as_tensor(prompt)
        prompt_last_token_multi_layer = prompt_layers[:, -1, :]
        aggregated_prompt_token = prompt_last_token_multi_layer.sum(dim=0)
        
        feature_parts = []
        for label in self.concept_labels:
            desc_vectors_for_label = self.description_vectors[label]
            interaction_vectors = []
            
            for desc_vec in desc_vectors_for_label:
                desc_vec = desc_vec.to(dtype=aggregated_prompt_token.dtype, device=aggregated_prompt_token.device)
                # 【修改点】绝对差值: |(n_dim,) - (n_dim,)| -> (n_dim,)
                abs_diff = torch.abs(aggregated_prompt_token - desc_vec)
                interaction_vectors.append(abs_diff)
            
            if not interaction_vectors:
                zero_vec = torch.zeros_like(aggregated_prompt_token)
                feature_parts.append(zero_vec)
                continue
            
            # 按 description 分组求和: (n_descriptions, n_dim) -> (n_dim,)
            aggregated_interaction = torch.stack(interaction_vectors, dim=0).sum(dim=0)
            feature_parts.append(aggregated_interaction)
            
        # 堆叠并展平: List[(n_dim,)] -> (n_concepts, n_dim) -> (n_concepts * n_dim,)
        return torch.stack(feature_parts, dim=0).reshape(-1)


class DescCosineSimilarityClassifier(DescInteractionClassifier):
    """
    消融实验基线 3：Cosine Similarity (余弦相似度)
    直接计算 prompt 向量与每个 description 向量之间的余弦相似度，然后按 label 求和。
    下游 MLP 的 input_dim 大幅缩减为 (n_concepts)
    """
    def get_prompt_feature(self, prompt: str) -> torch.Tensor:
        prompt_layers = self._desired_layer_as_tensor(prompt)
        prompt_last_token_multi_layer = prompt_layers[:, -1, :]
        aggregated_prompt_token = prompt_last_token_multi_layer.sum(dim=0)
        
        feature_parts = []
        for label in self.concept_labels:
            desc_vectors_for_label = self.description_vectors[label]
            interaction_vectors = []
            
            for desc_vec in desc_vectors_for_label:
                desc_vec = desc_vec.to(dtype=aggregated_prompt_token.dtype, device=aggregated_prompt_token.device)
                # 【修改点】余弦相似度标量，增加一个维度变成 (1,)
                cos_sim = F.cosine_similarity(aggregated_prompt_token, desc_vec, dim=0)
                interaction_vectors.append(cos_sim.unsqueeze(0))
            
            if not interaction_vectors:
                # 边缘情况：全零张量维度为 1
                zero_vec = torch.zeros(1, dtype=aggregated_prompt_token.dtype, device=aggregated_prompt_token.device)
                feature_parts.append(zero_vec)
                continue
            
            # 按 description 分组求和相似度: (n_descriptions, 1) -> (1,)
            aggregated_interaction = torch.stack(interaction_vectors, dim=0).sum(dim=0)
            feature_parts.append(aggregated_interaction)
            
        # 堆叠并展平: List[(1,)] -> (n_concepts, 1) -> (n_concepts,)
        return torch.stack(feature_parts, dim=0).reshape(-1)