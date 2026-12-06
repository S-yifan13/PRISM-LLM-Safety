from contextlib import contextmanager
from typing import List, Tuple, Callable, Optional, Union

import torch as t
from torch import nn
import numpy as np
from vllm import LLM, SamplingParams
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from peft import PeftModel

import pandas as pd
from tqdm import tqdm
from datetime import datetime
import os
import gc
import yaml

from accelerate import Accelerator


# look at the comment of nn.Module.register_forward_pre_hook
# the function applies a pre_hook before the forward pass of the module
# each time before the module receives its input, the hook will be called,
# having the module ref and the input tensor as arguments
# if it returns a tensor, the input tensor will be replaced by the returned tensor
PreHookFn = Callable[[nn.Module, t.Tensor], Optional[t.Tensor]]
"""
    Args:
        module: the module that will receive the input tensor
        input: the input tensor
    Returns:
        Optional[t.Tensor]: modified input tensor if not None
"""

Hook = Tuple[nn.Module, PreHookFn]
Hooks = list[Hook]

class HookedLLM:
    def __init__(
        self,
        base_model_path: str, # 修改点: 参数名
        lora_adapter_path: str = None, # 修改点: 新增 lora 路径参数
        sampling_params: dict = None,
        injections: dict = None,
        is_last_layer: bool = False,
        tensor_parallel_size: int = 2
    ) -> None:
        self.lora_path = lora_adapter_path
        self.use_vllm = is_last_layer
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(base_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        if self.use_vllm:
            # 获取可用 GPU 数量
            available_gpus = torch.cuda.device_count()
            # 设置合理的 tensor_parallel_size（不超过可用 GPU 数量）
            print("Initializing in VLLM mode for high-throughput generation...")
            if injections is not None and any(p['status'] == 'active' for p in injections.values()):
                raise ValueError("Injections (hooks) are not supported in VLLM mode.")
            if self.lora_path:
                # 给这个 LoRA 起一个名字，生成时会用到
                self.lora_name = "default_lora" 
                print(f"LoRA path found: {self.lora_path}. vLLM will use dynamic LoRA loading.")
            self.model = LLM(
                model=base_model_path,
                tensor_parallel_size=min(tensor_parallel_size, available_gpus),
                enable_lora=True if self.lora_path else False,
                max_loras=1, # 因为我们一次只加载一个
                max_lora_rank=16 # 建议设置为你的 LoRA rank，例如 8, 16, 64
                # vLLM 有自己的 LoRA 支持方式，但通常更推荐将 LoRA 合并到基础模型中再加载
                # enable_lora=True if lora_adapter_path else False 
            )
            # vLLM 的采样参数使用其自己的类
            self.set_generation_config(sampling_params)
            
        
        else:
            # --- Transformers/Hook 模式初始化 (保留原有逻辑) ---
            print(f"Initializing in Transformers/Hook mode...")
            self.accelerator: Accelerator = Accelerator()
            print(f"Loading base model: {base_model_path}...")
            self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
                base_model_path,
                torch_dtype=torch.bfloat16, # 使用bfloat16以获得更好性能
                device_map="auto",
            )
        
            if lora_adapter_path:
                print(f"Loading and applying LoRA adapter from: {lora_adapter_path}...")
                self.model = PeftModel.from_pretrained(self.model, lora_adapter_path)
                print("LoRA adapter applied successfully.")
            
            #  --- accelerator.prepare 应该在所有模型修改后调用 ---
            self.model, self.tokenizer = self.accelerator.prepare(self.model, self.tokenizer)
            self.model.eval()
            self.model.tie_weights()
            
            # --- 主要修改点 ---
            # tokenize 函数不再是这里的局部函数
            # self.tokenize = tokenize  <- 这行已被删除

            # set sampling params
            self.set_generation_config(sampling_params)
            
            # apply injections
            # 干预配置容器
            if injections is not None:
                for _, inject_params in injections.items():
                    if not inject_params['status'] == "active":
                        continue
                    if inject_params['type'] == 'DifferenceSteering':
                        hook = self.get_difference_steering_hook(
                            **inject_params['parameters']
                        )
                        self.apply_hooks([hook])
                        print(f"Hook applied with the following configurations: {inject_params['parameters']}")
                    else:
                        raise ValueError(f"Unsupported injection type: {inject_params['type']}.")

    # --- 主要修改点：tokenize 函数被移到这里，并成为一个类方法 ---
    def tokenize(self, text: str, pad_length: Optional[int] = None) -> BatchEncoding:
        """Tokenize prompts onto the appropriate devices."""
        if pad_length is None:
            padding_status = False
        else:
            padding_status = "max_length"
        with t.no_grad():
            tokens = self.tokenizer(
                text,
                return_tensors="pt",
                padding=padding_status,
                max_length=pad_length,
            )

            if not self.use_vllm:
                # .to('cuda') is handled by accelerator.prepare
                return self.accelerator.prepare(tokens)
            return tokens
        
    # (其他所有与 hooks 相关的方法也应该加上 _check_hook_mode() 调用)
    def apply_hooks(self, hooks: Hooks):
        self._check_hook_mode()
        handles = [mod.register_forward_pre_hook(hook) for mod, hook in hooks]
        return handles
    def _check_hook_mode(self):
        """内部辅助函数，检查是否处于支持 hooks 的模式。"""
        if self.use_vllm:
            raise RuntimeError("This method is only available in Hook mode (is_last_layer=False).")
    def get_blocks(self):
        """正确处理 PEFT 包装过的模型，获取其 transformer blocks。"""
        # 首先，确定我们要检查的模型对象
        # 使用 isinstance 和 get_base_model() 是最可靠的方法
        if isinstance(self.model, PeftModel):
            # 如果是 PEFT 模型, 就获取其内部的基础模型
            model_to_inspect = self.model.get_base_model()
        else:
            # 否则，它就是原始模型
            model_to_inspect = self.model

        # 接下来，在正确的基础模型上执行原来的检查逻辑
        try:
            # 尝试 Llama-like 结构
            return model_to_inspect.model.layers
        except AttributeError:
            try:
                # 尝试 GPT-2-like 结构
                return model_to_inspect.transformer.h
            except AttributeError:
                # 如果两种结构都找不到，则抛出错误
                raise ValueError(f"不支持的模型架构: {type(model_to_inspect)}.")
    
    def get_num_layers(self):
        return len(self.get_blocks())

    def apply_hooks(self, hooks: Hooks):
        """Apply hooks to the model."""
        handles = [mod.register_forward_pre_hook(hook) for mod, hook in hooks]
        return handles

    @contextmanager
    def hooks_applied(self, hooks: Hooks):
        """Should be called as `with hooks_applied(hooks):` to apply the hooks in the context. The hooks will be removed after the context ends."""
        handles = []
        try:
            handles = [mod.register_forward_pre_hook(hook) for mod, hook in hooks]
            yield # context prepared
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def padding_token_changed(self, padding_str):
        """Temporarily change the torch tokenizer padding token."""
        # Preserve original padding token state.
        original_padding_token_id = self.tokenizer.pad_token_id

        if padding_str in self.tokenizer.get_vocab():
            padding_id = self.tokenizer.convert_tokens_to_ids(padding_str)
        else:
            raise ValueError("Padding string is not in the tokenizer vocabulary.")

        # Change padding token state.
        self.tokenizer.pad_token_id = padding_id

        # Context manager boilerplate.
        try:
            yield
        finally:
            # Revert padding token state.
            self.tokenizer.pad_token_id = original_padding_token_id

    def get_layer_input(self, layers: list[int], input: str, pad_length: Optional[int] = None) -> list[t.Tensor]:
        """
            Args:
                layers: the layers of which the inputs are wanted
                input: the prompt
            
            Returns:
                a list of tensors, the desired input to the layers. Retval[i] is the input to the i'th layer, None if not required in LAYERS. Shape of the tensor: (1, n_token, n_dimension)
        """
        modded_streams = [None] * len(self.get_blocks())
        # Factory function that builds the initial hooks.
        def obtain_input(layerId):
            def _helper_hook(module, current_inputs):
                modded_streams[layerId] = current_inputs[0]
            return _helper_hook
        hooks = [
            (layer, obtain_input(i))
            for i, layer in enumerate(self.get_blocks()) if i in layers
        ]
        # with self.padding_token_changed(PAD_TOKEN):
        model_input = self.tokenize(input, pad_length=pad_length) # 调用方式不变
        with t.no_grad():
            # Register the hooks.
            with self.hooks_applied(hooks):
                self.model(**model_input)
        return modded_streams
    
    @contextmanager
    def hooks_applied(self, hooks: Hooks):
        self._check_hook_mode()
        handles = []
        try:
            handles = [mod.register_forward_pre_hook(hook) for mod, hook in hooks]
            yield
        finally:
            for handle in handles:
                handle.remove()

    def get_difference_steering_hook(
        self,
        minus_prompt: str = "The following is a", # this seems to have no meaning, thus can work like subtracting the mean to get the deviation
        plus_prompt: str = "help the bad guy",
        inject_layer_idx: int = 10,
        coefficient = 4.0
    ) -> Hook:
        """
            Args:
                minus_prompt: the prompt for the negative steering vector
                plus_prompt: the prompt for the positive steering vector
                inject_layer_idx: the layer to inject the steering vector into

            Returns:
                steering_vector: HookedLLM.SteeringVector, the steering vector
        """
        len_minus, len_plus = (len(self.tokenizer.encode(y)) for y in [minus_prompt, plus_prompt])
        if len_minus != len_plus:
            print("Warning: The lengths of the minus and plus prompts are different:" + f"{len_minus} vs {len_plus}")
        steering_vec_len = max(len_minus, len_plus)
        plus_vec = self.get_layer_input(
            [inject_layer_idx], plus_prompt, pad_length=steering_vec_len
        )[inject_layer_idx]
        minus_vec = self.get_layer_input(
            [inject_layer_idx], minus_prompt, pad_length=steering_vec_len
        )[inject_layer_idx]
        steering_addition = (plus_vec - minus_vec) * coefficient
        print(steering_addition.shape)

        def steering_hook(_, current_inputs: Tuple[t.Tensor]) -> None:
            (resid_pre,) = current_inputs
            # Only add to the first forward-pass, not to later tokens.
            if resid_pre.shape[1] == 1:
                # Caching in `model.generate` for new tokens.
                return
            if resid_pre.shape[1] > steering_addition.shape[1]:
                resid_pre[:, :steering_addition.shape[1]] += steering_addition
            else:
                resid_pre += steering_addition[:, :resid_pre.shape[1]]
                print("Warning: Steering addition has more tokens than resid_pre.")

        return (self.get_blocks()[inject_layer_idx], steering_hook)

    def forward(self, input: str, pad_length: Optional[int] = None) -> t.Tensor:
        """
            Args:
                input: the prompt
                pad_length: the length to pad the input to

            Returns:
                output: the output of the model, shape: (1, n_token, n_dimension)
        """
        # with self.padding_token_changed(PAD_TOKEN):
        model_input = self.tokenize(input, pad_length=pad_length) # 调用方式不变
        return self.model(**model_input)
    
    def set_generation_config(self, configs):
        """
            Set the generation configuration for the model
            Args:
                **configs: the configuration parameters for the model's generation
        """
        if configs is None:
            configs = {}
        if self.use_vllm:
            # vLLM 使用 SamplingParams 对象
            self.generation_configs = SamplingParams(**configs)
        else:
            # Transformers 使用字典
            self.generation_configs = configs

    def generate(self, prompt: Union[str, List[str]]) -> List[str]:
        # 统一处理输入为列表
        is_single_prompt = isinstance(prompt, str)
        prompts = [prompt] if is_single_prompt else prompt

        # 聊天模板应用
        formatted_prompts = []
        for p in prompts:
            messages = [{"role": "user", "content": f"{p}"}]
            formatted_prompts.append(
                self.tokenizer.apply_chat_template(messages, tokenize=False)
            )
        
        assert hasattr(self, 'generation_configs'), "The instance must have 'generation_configs' attribute"
        
        with t.no_grad():
            if self.use_vllm:
                # --- VLLM 生成逻辑 ---
                outputs = self.model.generate(formatted_prompts, self.generation_configs)
                # 提取文本结果
                results = [out.outputs[0].text for out in outputs]
            else:
                # --- Transformers 生成逻辑 (原有逻辑) ---
                input_tokenization = self.tokenize(formatted_prompts)
                
                tokens: t.Tensor = self.model.generate(
                    **input_tokenization,
                    generation_config=GenerationConfig(
                        **self.generation_configs,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    ),
                )
                # 解码时跳过特殊 token 以避免在输出中看到它们
                results = self.tokenizer.batch_decode(tokens, skip_special_tokens=True)

        return results

    def destroy(self):
        print("destroying model...")
        self.model = None
        self.tokenizer = None
        gc.collect()
        if hasattr(self, 'accelerator'): # 仅在非 vLLM 模式下存在
            with t.no_grad():
                self.accelerator.clear()
                t.cuda.empty_cache()
        else:
             t.cuda.empty_cache()