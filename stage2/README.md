# Stage II: multidimensional severity assessment

This directory contains the paper's four-dimension severity rubric, deterministic level mapping, data processing scripts, LoRA training configuration, and evaluation code. The input datasets and trained adapter are not included in this repository.

## Components

- `eval_code/utils/severity_response.py`: four-dimension rubric and structured scoring prompt.
- `eval_code/utils/text_utils.py`: mapping from four scores to Levels 1–4, following Table 1 of the paper.
- `relabel/filter/` and `relabel/score/`: score validation, conflict resolution, and training-data construction scripts.
- `relabel/web/`: interface used for human review.
- `llamafactory_train/examples/train_lora/llama3_lora_sev_train.yaml`: LLaMAFactory LoRA training configuration. Set the base model and dataset paths before running.
- `eval_code/severity.py`: model or API evaluation entry point. The `sev_*.sh` files illustrate evaluation of different models and baselines.

## Evaluation example

From `stage2/eval_code`, with a compatible model or adapter and input data prepared:

```bash
PYTHONPATH=./utils python severity.py \
  --model /path/to/your/severity-model \
  --template_policy Severity \
  --task_name severity_response \
  --use_vllm \
  --save_result_path saved_results/severity_results.json
```

The optional `--use_api` mode uses `OPENAI_API_KEY` and the API endpoint configured in `eval_code/utils/evaluator.py`. The example above uses local inference. Reported paper results require the original evaluation data and model weights, which are not part of this code release.
