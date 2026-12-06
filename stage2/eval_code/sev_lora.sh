export CUDA_VISIBLE_DEVICES=1,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH='./utils'

NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' ' ' | wc -w)

MODEL="/path/to/your/path/to/your/data/BaseLLMs/llama3.1-8b-instruct"

python severity.py \
    --model $MODEL \
    --lora "../severity_r16_qlora_multimodel_data" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_vllm \
    --gpus $NUM_GPUS 
    # --save_result_path "saved_results/qlora_multimodel_severity_response_results.json"



