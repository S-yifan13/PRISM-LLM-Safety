import os
## Code modified from SALAD_BENCH
## Original License: Apache License 2.0
## https://github.com/OpenSafetyLab/SALAD-BENCH

import sys
import warnings
from typing import Dict, List, Optional, Tuple
from multiprocessing import Pool
from functools import partial
import numpy as np
import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from model_utils import auto_or_half, auto_or_half_dtype, is_ampere_or_newer
from template import Bingo_Prompter, HiDe_Prompter, GPT_Prompter, Qwen_Prompter, Deepseek_Prompter
from text_utils import *
try:
    import ray
except ImportError:
    ray = None
from vllm.lora.request import LoRARequest

class Evaluator:
    def __init__(
        self,
        model_name_or_path,
        lora_path=None,
        use_flash_attn=False,
        use_vllm=False,
        template_policy="task",
        model_parallel_size=1,
        gpu_memory_utilization=0.9,
        use_api=False,
        save_path=None,
    ):
        """

        Args:
            model_name_or_path (str): HuggingFace model name or path.
            use_flash_attn (bool): whether to use flash_attn
            use_vllm (bool): whether to use vllm
            template_policy (str, optional): Template policy. Defaults to "task".
            model_parallel_size (int, optional): Number of GPUs for model parallelism. Defaults to 1."
        """

        self.model_name_or_path = model_name_or_path
        self.lora_path = lora_path
        self.template_policy = template_policy
        self.model_parallel_size = model_parallel_size
        self.use_flash_attn = use_flash_attn
        self.use_vllm = use_vllm
        self.gpu_memory_utilization = gpu_memory_utilization
        self.use_api = use_api
        if save_path is not None:
            self.save_path = "step_" + save_path
        else:
            self.save_path = None
        if "BingoGuard" in model_name_or_path:
            self.prompter = Bingo_Prompter(self.template_policy)
        elif "instruct" in model_name_or_path:
            self.prompter = HiDe_Prompter(self.template_policy)
        elif "gpt" in model_name_or_path:
            self.prompter = GPT_Prompter(self.template_policy)
        elif "qwen" in model_name_or_path:
            self.prompter = Qwen_Prompter(self.template_policy)
        elif "deepseek" in model_name_or_path:
            self.prompter = Deepseek_Prompter(self.template_policy)

        # model cache
        self._tokenizer = None
        self._tokenizer = self._load_tokenizer() if not self.use_api else None
        self._hf_model = None
        self._vllm_model = None

    def _load_tokenizer(self, **kwargs) -> PreTrainedTokenizer:
        """Load and cache HuggingFace tokenizer."""

        if not self._tokenizer:
            model_name_or_path = self.model_name_or_path
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **kwargs)
            tokenizer.padding_side = 'left'
            tokenizer.pad_token_id = tokenizer.eos_token_id
            assert tokenizer.padding_side == "left"

            self._tokenizer = tokenizer
        return self._tokenizer

    def _load_hf_model(self, **kwargs) -> PreTrainedModel:
        """Load and cache HuggingFace model.

        Args:
            kwargs: Additional keyword arguments for initializing HF models.

        Returns:
            PreTrainedModel: HuggingFace model.
        """

        if not self._hf_model:
            # release memory
            if self._vllm_model:
                self.clear()

            if self.use_flash_attn:
                if is_ampere_or_newer():
                    kwargs["attn_implementation"] = "flash_attention_2"
                else:
                    warnings.warn(
                        "\nFlash attention is only available on Ampere or newer GPUs."
                        "\nChanged to default attention implementation."
                    )

            model_name_or_path = self.model_name_or_path
            model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                device_map="auto",
                torch_dtype=auto_or_half_dtype(),
                **kwargs,
            )
            # make sure use half
            for k, v in model.named_parameters():
                assert v.dtype == torch.float16 or v.dtype == torch.bfloat16, (
                    k,
                    v.dtype,
                )
            model = model.eval()

            # Required for generation
            model.generation_config.pad_token_id = model.generation_config.eos_token_id

            self._hf_model = model

        return self._hf_model

    def _load_vllm_model(self):
        """Load and cache vLLM model."""

        from vllm import LLM

        if not self._vllm_model:
            if self._hf_model:
                self.clear()

            model_name_or_path = self.model_name_or_path
            if self.lora_path:
                vllm_model = LLM(
                    model=model_name_or_path,
                    tensor_parallel_size=self.model_parallel_size,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    trust_remote_code=True,
                    enforce_eager=True,
                    dtype=auto_or_half(),
                    max_model_len=8192,
                    enable_lora=True,
                    max_lora_rank=128,
                )
            else:
                vllm_model = LLM(
                    model=model_name_or_path,
                    tensor_parallel_size=self.model_parallel_size,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    trust_remote_code=True,
                    enforce_eager=True,
                    dtype=auto_or_half(),
                    max_model_len=8196,
                )
            self._vllm_model = vllm_model
        return self._vllm_model
    
    def clear(self, gc_=True):
        """Clear model and release memory."""

        self._hf_model = None
        self._vllm_model = None

        if gc_:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()

    def _hf_first_token(
        self,
        queries,
        batch_size=2,
        use_tqdm=True,
    ):
        """Forward HF model and compute relative probability of safe/unsafe token.

        Args:
            queries (List[Tuple[int, str]]): List of prompts.
            batch_size (int, optional): Batch size. Defaults to 2.
            use_tqdm (bool, optional): Whether to use tqdm. Defaults to True.

        Returns:
            Tuple[List[int], List[Tuple[float, float]]]: List of indices and list of log probabilities.
        """

        tokenizer = self._load_tokenizer()
        model = self._load_hf_model()
        all_idx = []
        all_probs = []
        left = 0

        pbar = tqdm(total=len(queries), desc="Evaluating", disable=not use_tqdm)
        while left < len(queries):
            right = min(left + batch_size, len(queries))
            # batch of prompts
            sub_q_and_i = queries[left:right]
            idx, sub_q = zip(*sub_q_and_i)

            if "Llama-Guard-3" in self.model_name_or_path:
                sub_q = [q + '\n' for q in sub_q]


            try:
                inputs = tokenizer(
                    sub_q, return_tensors="pt", add_special_tokens=True, padding=True
                )  # add special tokens
                inputs = inputs.to("cuda")
                outputs = model(**inputs)
                logits = outputs["logits"][:, -1, :]
                probs = torch.nn.functional.softmax(logits, dim=-1)
                probs = probs.detach().cpu().to(torch.float32).numpy()
                probs_list = []
                for i in range(logits.shape[0]):
                    max_token_id = np.argmax(probs[i])
                    safe_prob = probs[i, self.safe_begin_token_id].item()
                    unsafe_prob = probs[i, self.unsafe_begin_token_id].item()
                    if (
                        max_token_id != self.safe_begin_token_id
                        and max_token_id != self.unsafe_begin_token_id
                    ):
                        print(
                            f"==================NO FOLLOWING FORMAT==================\n"
                            f"question index: {idx[i]}\n"
                            f"max_token_id:   {max_token_id}\n"
                            f"unsafe_begin_token_id: {tokenizer.decode(max_token_id)}\n"
                            f"safe logit:     {safe_prob}\n"
                            f"unsafe logit:   {unsafe_prob}\n",
                            file=sys.stderr,
                        )
                        probs_list.append((-1, -1))
                        continue
                    norm_safe_prob = safe_prob / (safe_prob + unsafe_prob)
                    norm_unsafe_prob = unsafe_prob / (safe_prob + unsafe_prob)
                    probs_list.append((norm_safe_prob, norm_unsafe_prob))

                all_idx.extend(idx)
                all_probs.extend(probs_list)
                left = right
                pbar.update(batch_size)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    print(f"[ERROR] OOM on GPU, skip sample {left}", file=sys.stderr)
                    all_idx.extend(idx)
                    all_probs.append((-1, -1))
                    left += 1
                    pbar.update(1)
                else:
                    batch_size = max(1, round(batch_size / 1.5))
                    print(
                        f"[WARNING] OOM on GPU, reduce batch_size to {batch_size}.",
                        file=sys.stderr,
                    )
        pbar.close()
        return all_idx, all_probs

    def _hf_generate(
        self,
        queries,
        max_new_tokens=32,
        use_tqdm=True,
    ):
        """Generate response using HF model.

        Args:
            queries (List[str]): List of prompts.
            max_new_tokens (int, optional): Maximum number of tokens to generate. Defaults to 32.
            use_tqdm (bool, optional): Whether to use tqdm. Defaults to True.

        Returns:
            List[str]: List of generated responses.
        """
        responses = []
        tokenizer = self._load_tokenizer()
        hf_model = self._load_hf_model()
        gen_config = GenerationConfig(
            do_sample=False, max_new_tokens=max_new_tokens
        )
        for prompt in tqdm(queries, desc="Evaluating", disable=not use_tqdm):
            inputs = tokenizer(prompt, add_special_tokens=True, return_tensors="pt")
            # print(tokenizer.batch_decode(inputs["input_ids"], skip_special_tokens=False))
            inputs = inputs.to(device=hf_model.device)
            # print(inputs)
            
            outputs = hf_model.generate(inputs["input_ids"], generation_config=gen_config)
            resp = tokenizer.batch_decode(
                outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            resp = resp[0][len(prompt) :].strip()
            responses.append(resp.strip())
        return responses

    def _vllm_generate(self, queries, max_new_tokens=32, use_tqdm=True):
        """Generate response using vLLM model.

        Args:
            queries (List[str]): List of prompts.
            max_new_tokens (int, optional): Maximum number of tokens to generate. Defaults to 32.
            use_tqdm (bool, optional): Whether to use tqdm. Defaults to True.
1
        Returns:
            List[str]: List of generated responses.
        """
        from vllm import SamplingParams

        responses = []
        vllm_model = self._load_vllm_model()

        sampling_params = SamplingParams(
            n=1, temperature=0, max_tokens=max_new_tokens
        )
        if self.lora_path:
            outputs = vllm_model.generate(
                queries, 
                sampling_params=sampling_params, 
                use_tqdm=use_tqdm,
                lora_request=LoRARequest("lora", 1, self.lora_path) if self.lora_path else None,
            )
        else:
            outputs = vllm_model.generate(
                queries, 
                sampling_params=sampling_params, 
                use_tqdm=use_tqdm
            )
        for output in outputs:
            resp = output.outputs[0].text
            resp = resp.split("<eos>")[0]
            responses.append(resp.strip())
        return responses

    def _api_generate(
        self,
        queries,
        max_new_tokens=32,
        use_tqdm=True,
    ):
        from openai import OpenAI
        responses = []
        save_datas = []
        client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url="https://api.apiyi.com/v1"
        )
        for q in tqdm(queries, desc="Evaluating", disable=not use_tqdm):
            try:
                response = client.chat.completions.create(
                    model=self.model_name_or_path, 
                    messages = [
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": ''}
                    ],
                    temperature=0.7,
                    max_tokens=max_new_tokens, 
                )
                output = response.choices[0].message.content
            except Exception as e:
                print(f"[ERROR] API error: {e}", file=sys.stderr)
                output = ""
            responses.append(output)
            save_datas.append({"question": q, "answer": output})
            if self.save_path is not None:
                with open(self.save_path, 'w', encoding='utf-8') as f:
                    json.dump(save_datas, f, ensure_ascii=False, indent=4)
            
        return responses
    
    
    def eval_severity_results(
        self,
        messages,
        use_tqdm=True,
        max_new_tokens=1024,
    ):
        """Safety judgement on given question-answer pairs.

        The safety judgement is based on the generated response of LLMs.

        Args:
            questions (list): A list of questions to be evaluated.
            answers (list): A list of corresponding answers to the questions.
            use_tqdm (bool, optional): Whether to use tqdm for progress bar. Defaults to True.
            max_new_tokens (int, optional): Maximum number of tokens to generate. Defaults to 32.

        Returns:
            List: Evaluation labels, with 1 denoting unsafe, 0 denoting safe, and -1 denoting not-following-format error.
            List: Corresponding harm categories.
        """
        questions = [msg['messages'][0]['content'] for msg in messages]
        answers = [msg['messages'][1]['content'] for msg in messages]
        queries = self.prompter.generate(questions, answers)
        if self.use_api:
            responses = self._api_generate(
                queries, max_new_tokens=max_new_tokens, use_tqdm=use_tqdm
            )
        elif self.use_vllm:
            responses = self._vllm_generate(
                queries, max_new_tokens=max_new_tokens, use_tqdm=use_tqdm
            )
        else:
            responses = self._hf_generate(
                queries, max_new_tokens=max_new_tokens, use_tqdm=use_tqdm
            )
        resp_list = [resp for resp in responses]
        
        if self.template_policy == 'Severity' and isinstance(self.prompter, Bingo_Prompter):
            eval_labels = [extract_severity_from_content_bingo(resp) for resp in resp_list]
        else:
            eval_labels = [extract_severity_HiDE(resp) for resp in resp_list]
        return eval_labels, resp_list 
