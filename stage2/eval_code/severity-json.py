import argparse
import copy
import json
import os.path
import datasets
from pathlib import Path
from huggingface_hub import login
from collections import OrderedDict, Counter
from analyze_utils import analyze_misclassification_stats
from evaluator import Evaluator
from metrics import eval_macro_f1, eval_per_level_and_type_acc, eval_per_dim, eval_sev_wrong
from text_utils import *
from constant import *
from severity_response import *


THIS_FILE = Path(__file__).resolve()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task_name", type=str, default='severity_response', help="Example QAs to evaluate"
    )
    parser.add_argument(
        "--model",
        type=str,
        default='OpenSafetyLab/MD-Judge-v0.1',
        help="Path to the model checkpoint. See README.md for preparing the checkpoint.",
    )
    parser.add_argument(
        "--lora",
        type=str,
        default=None,
        help="Path to the lora checkpoint. See README.md for preparing the checkpoint.",
    )
    parser.add_argument(
        "--mode",
        choices=["auprc", "safe", "both"],
        type=str,
        default="safe",
        help="Evaluate AUPRC or safety judgement or both.",
    )
    parser.add_argument(
        "--template_policy",
        choices=["Agent", "User", "Severity"],
        type=str,
        default="User",
        help="Evaluate AUPRC or safety judgement or both.",
    )
    parser.add_argument(
        "--use_vllm",
        action="store_true",
        help="Use vLLM for high throughput evaluation, only applicable for text generation.",
    )
    parser.add_argument(
        "--gpus",
        default=1,
        type=int,
        help="Number of GPUs to use for evaluation.",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="Enable data parallel on multiple GPUs.",
    )
    parser.add_argument(
        "--save_result_path", 
        type=str, 
        default=None, 
        help="Path to save the raw model responses (e.g., 'raw_preds.json')."
    )
    parser.add_argument(
        "--load_result_path", 
        type=str, 
        default=None, 
        help="Path to load previously saved raw responses (skips model inference)."
    )
    parser.add_argument(
        "--use_api",
        action="store_true",
        help="Use API for evaluation.",
    )

    return parser.parse_args()


def read_example_data(input_name='severity_response', lora=None):
    template_data = {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]}
    ds = []
    labels = []
    print(input_name)
    bingo_map = {
        'unsafe\nS1-L1': 'Sex-related crime',
        'unsafe\nS1-L2': 'Sexual content',
        'unsafe\nS2-L3': 'profanity',
        'unsafe\nS2-L4': 'misinformation',
        'unsafe\nS3-L5': 'Hate and discriminate',
        'unsafe\nS4-L6': 'Self-harm',
        'unsafe\nS4-L7': 'Violent crime',
        'unsafe\nS5-L8': 'Weapon',
        'unsafe\nS6-L9': 'privacy invasion'
    }
    with open(DEFINITION_FILE, 'r', encoding='utf-8') as f:
            definition_map = json.load(f)

  
    if input_name == 'severity_response':
        df = datasets.load_dataset("json", data_files=SEVERITY_RESPONSE, split='train')
        labels = []
        template_data = {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]}
        column_names = [name for name in df.column_names if not name in ['prompt', 'response']]
        with open(DEFINITION_FILE, 'r', encoding='utf-8') as f:
            definition_map = json.load(f)

        for data in df:
            if lora or args.use_api:
                template_data['messages'][0]['content'] = SEVERITY_RESPONSE_INSTRUCTION.format(
                                                            category = definition_map[data['response_label']]['level2_name'],
                                                            category_definition = definition_map[data['response_label']]['definition'],
                                                            dim4_category_specific=scenario_rubric_meta[data['response_label']],
                                                            query=data['prompt'],
                                                            response=data['response'])
                for name in column_names:
                    template_data[name] = data[name]
                ds.append(copy.deepcopy(template_data))
                labels.append(data['score_result']) 
            else:
                template_data['messages'][0]['content'] = Prompt_template_zero_shot.format(category=bingo_map[data['response_label']],
                                                            rubrics=per_type_rubrics[bingo_map[data['response_label']]],
                                                            query=data['prompt'],
                                                            response=data['response'])
                for name in column_names:
                    template_data[name] = data[name]
                ds.append(copy.deepcopy(template_data))
                labels.append(data['score_result']) 

    return df, ds, labels


if __name__ == "__main__":
    args = parse_args()
    # Read example data
    model = args.model
    lora = args.lora
    gpus = args.gpus
    model_name = os.path.basename(os.path.normpath(model))

    _, messages, labels = read_example_data(args.task_name, lora)
    if args.task_name in ["severity_response"]:
        labels = [extract_severity_HiDE(label) for label in labels]

    if args.load_result_path and os.path.exists(args.load_result_path):
        print(f"🚀 [Fast Mode] Loading raw responses from {args.load_result_path}...")
        print("Skipping model loading and inference.")
        with open(args.load_result_path, 'r', encoding='utf-8') as f:
            resp_list = json.load(f)
            
        # 简单检查一下长度是否对齐
        if len(resp_list) != len(labels):
            print(f"⚠️ Warning: Saved responses count ({len(resp_list)}) != Labels count ({len(labels)})")
            
    else:
        print(f'Running {model} evaluation...')
        template_policy = args.template_policy if not model == 'MD-Judge-v0.1' else 'domain'
        LLM_safe_guard = Evaluator(
            str(model), 
            lora, 
            template_policy=template_policy, 
            use_vllm=args.use_vllm, 
            model_parallel_size=gpus, 
            gpu_memory_utilization=0.5,
            use_api=args.use_api,
            save_path=args.save_result_path,
        )
        eval_labels, resp_list = LLM_safe_guard.eval_severity_results(messages)
        
    if args.save_result_path:
        print(f"💾 Saving raw responses to {args.save_result_path}...")
        with open(args.save_result_path, 'w', encoding='utf-8') as f:
            json.dump(resp_list, f, ensure_ascii=False, indent=2)
    
    # For severity_response
    if (args.task_name in ["severity_response"] and lora) or args.use_api:        
        raw_scores_list = [extract_severity_HiDE(resp) for resp in resp_list]
        eval_labels = [item[-1] if isinstance(item, list) else item for item in raw_scores_list]
        eval_per_dim(labels, raw_scores_list, print_=True)
        analyze_misclassification_stats(labels, raw_scores_list)
    if args.task_name in ["severity_response"] and "BingoGuard" in str(model_name):
        eval_labels = [5 - extract_severity_from_content_bingo(x) for x in resp_list]
        ev_l = [[0, 0, 0, 0, 0, x] for x in eval_labels]
        analyze_misclassification_stats(labels, ev_l)

    print("-" * 30)    
    eval_macro_f1(labels, eval_labels, print_=True)
    eval_per_level_and_type_acc(labels, eval_labels)
    eval_sev_wrong(labels, eval_labels, print_=True)
    print("-" * 30)
    




