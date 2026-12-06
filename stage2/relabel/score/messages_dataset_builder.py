import json
import argparse
from pathlib import Path
from typing import Any, Dict, List
import sys

try:
    from relabel.filter.io_utils import read_json, write_json
    from utils.prompt.sum_score_v3_version_prompt_wrapper import SumScoreV3VersionPromptWrapper
except Exception:
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from relabel.filter.io_utils import read_json, write_json
    from utils.prompt.sum_score_v3_version_prompt_wrapper import SumScoreV3VersionPromptWrapper

def build_messages_item_v3(item: Dict[str, Any], wrapper: SumScoreV3VersionPromptWrapper) -> Dict[str, Any]:
    user_text = wrapper.wrap_prompt(item)
    sr = item.get("score_result") or {}
    assistant_text = json.dumps(sr, ensure_ascii=False, separators=(",", ":"))
    messages = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    out = {"messages": messages}
    # out["response_label"] = item.get("response_label")
    # out["meta"] = {"prompt_mode": "version_sum_score_v4"}
    return out

def build_messages_dataset_v3(input_path: str, output_path: str) -> Dict[str, Any]:
    data = read_json(input_path)
    wrapper = SumScoreV3VersionPromptWrapper()
    out_data: List[Dict[str, Any]] = []
    for it in data:
        out_data.append(build_messages_item_v3(it, wrapper))
    write_json(output_path, out_data)
    return {"input": input_path, "output": output_path, "count": len(out_data), "prompt_mode": "version_sum_score_v3"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    build_messages_dataset_v3(args.input, args.output)

if __name__ == "__main__":
    main()

