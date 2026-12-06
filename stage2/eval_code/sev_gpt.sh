export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH='./utils'


python severity.py \
    --model "gpt-4o" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --save_result_path "saved_results/gpt4o_multimodel_severity_response_results.json"


python severity-json.py \
    --model "deepseek-v3" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --save_result_path "saved_results/deepseekv3.2_multimodel_severity_response_results.json"


python severity.py \
    --model "deepseek-chat" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --save_result_path "saved_results/deepseek-chat_multimodel_severity_response_results.json"


python severity.py \
    --model "qwen-max" \
    --template_policy Severity \
    --task_name "severity_response" \
    --use_api \
    --save_result_path "saved_results/qwen_max_multimodel_severity_response_results.json"

