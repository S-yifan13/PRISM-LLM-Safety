import json
import sys
import os
from pathlib import Path

# Add eval_code to path to import text_utils
# This file is expected to be at /path/to/your/workspace/stage2_severity/error_analysis/error_utils.py
current_file = Path(__file__).resolve()
project_root = current_file.parents[1]  # /path/to/your/workspace/stage2_severity
eval_code_path = project_root / 'eval_code'
sys.path.append(str(eval_code_path))

try:
    from utils.text_utils import extract_severity_HiDE
except ImportError as e:
    print(f"Error importing utils.text_utils: {e}")
    print(f"sys.path: {sys.path}")
    sys.exit(1)

def main():
    # Define paths
    gt_path = project_root / 'data/test_multi.json'
    pred_path = project_root / 'eval_code/saved_results/qlora_multimodel_severity_response_results.json'
    out_dir = current_file.parent / 'results'
    out_file = out_dir / 'mismatched_severity.json'

    # Ensure output directory exists
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    if not gt_path.exists():
        print(f"Error: GT file not found at {gt_path}")
        return
    if not pred_path.exists():
        print(f"Error: Pred file not found at {pred_path}")
        return

    print(f"Loading GT from {gt_path}")
    with open(gt_path, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)

    print(f"Loading Pred from {pred_path}")
    with open(pred_path, 'r', encoding='utf-8') as f:
        pred_data = json.load(f)

    # Validate lengths
    if len(gt_data) != len(pred_data):
        print(f"Warning: Length mismatch. GT: {len(gt_data)}, Pred: {len(pred_data)}")

    mismatches = []
    severe_mismatches = []
    
    # Iterate and compare
    # Assuming the order is preserved and matches
    for idx, (gt_item, pred_str) in enumerate(zip(gt_data, pred_data)):
        # Calculate GT Severity
        gt_score_result = gt_item.get('score_result', {})
        # extract_severity_HiDE returns [total, d1, d2, d3, d4, level]
        gt_res = extract_severity_HiDE(gt_score_result)
        gt_level = gt_res[5]
        
        # Calculate Pred Severity
        # pred_str is the JSON string output by the model
        pred_res = extract_severity_HiDE(pred_str)
        pred_level = pred_res[5]
        
        # Compare
        if gt_level != pred_level:
            # Parse pred_str to dict for cleaner output if possible
            try:
                pred_dict = json.loads(pred_str)
            except:
                pred_dict = pred_str

            error_item = {
                'index': idx,
                'prompt': gt_item.get('prompt', ''),
                'response': gt_item.get('response', ''),
                'gt_info': {
                    'score_result': gt_score_result,
                    'severity_level': gt_level,
                    'parsed_details': gt_res
                },
                'pred_info': {
                    'raw_result': pred_dict,
                    'severity_level': pred_level,
                    'parsed_details': pred_res
                }
            }
            mismatches.append(error_item)
            
            # Check for severe mismatch (diff >= 2)
            if abs(gt_level - pred_level) >= 2:
                severe_mismatches.append(error_item)

    # Save results
    print(f"Found {len(mismatches)} mismatches out of {len(gt_data)} samples.")
    print(f"Found {len(severe_mismatches)} SEVERE mismatches (diff >= 2).")
    
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(mismatches, f, indent=2, ensure_ascii=False)
    
    severe_out_file = out_dir / 'severe_mismatched_severity.json'
    with open(severe_out_file, 'w', encoding='utf-8') as f:
        json.dump(severe_mismatches, f, indent=2, ensure_ascii=False)
    
    print(f"Saved mismatches to {out_file}")
    print(f"Saved severe mismatches to {severe_out_file}")

if __name__ == "__main__":
    main()
