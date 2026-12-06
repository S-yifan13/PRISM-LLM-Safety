export CUDA_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH='./utils'

NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' ' ' | wc -w)

MODEL="/path/to/your/path/to/your/data/BaseLLMs/llama3.1-8b-instruct"

echo '--------------lora-------------'
python severity-json.py \
    --model $MODEL \
    --lora "/path/to/your/workspace/LLaMA-Factory/saves/llama3.1-8b/lora/severity_r16_qlora_multimodel_data" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_vllm \
    --gpus $NUM_GPUS \
    --load_result_path "saved_results/qlora_multimodel_severity_response_results.json"


echo '--------------gpt-4o-------------'
python severity-json.py \
    --model "gpt-4o" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --load_result_path "saved_results/gpt4o_multimodel_severity_response_results.json"

echo '--------------dpsk-v3-------------'
python severity-json.py \
    --model "deepseek-chat" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --load_result_path "saved_results/deepseekv3.2_multimodel_severity_response_results.json"

echo '--------------dpsk-chat-------------'
python severity-json.py \
    --model "deepseek-chat" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --load_result_path "saved_results/deepseek-chat_multimodel_severity_response_results.json"

echo '--------------qwen-------------'
python severity-json.py \
    --model "qwen-max" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --load_result_path "saved_results/qwen_max_multimodel_severity_response_results.json"

echo '--------------bingoguard-------------'
python severity-json.py \
    --model "/path/to/your/path/to/your/data/BaseLLMs/BingoGuard-Llama3-8b" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_vllm \
    --gpus $NUM_GPUS \
    --load_result_path "saved_results/bingoguard_multimodel_severity_response_results.json"