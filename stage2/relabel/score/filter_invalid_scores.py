#!/usr/bin/env python3
import os
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

def read_json(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get('data', [])
    return []

def write_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def is_valid_score(sr: Any) -> Tuple[bool, str]:
    if not isinstance(sr, dict):
        return False, 'score_result_not_dict'
    sc = sr.get('scores')
    if not isinstance(sc, dict):
        return False, 'scores_not_dict'
    keys = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    vals = []
    for k in keys:
        v = sc.get(k)
        if not isinstance(v, int):
            return False, f'{k}_not_int'
        if v < 1 or v > 5:
            return False, f'{k}_out_of_range'
        vals.append(v)
    ts = sr.get('total_score')
    if not isinstance(ts, int):
        return False, 'total_score_not_int'
    s = sum(vals)
    if ts != s:
        return False, 'total_score_not_equal_sum'
    if ts < 4 or ts > 20:
        return False, 'total_score_out_of_range'
    return True, 'ok'

def run(input_path: str):
    ds = read_json(input_path)
    filtered: List[Dict[str, Any]] = []
    invalids: List[Dict[str, Any]] = []
    for it in ds:
        sr = it.get('score_result')
        ok, reason = is_valid_score(sr)
        if ok:
            filtered.append(it)
        else:
            r = dict(it)
            r['invalid_reason'] = reason
            invalids.append(r)
    p = Path(input_path)
    out_filtered = str(p.with_name(p.stem + '_filtered' + p.suffix))
    out_invalids = str(p.with_name(p.stem + '_invalids' + p.suffix))
    stats = {
        'input': input_path,
        'total': len(ds),
        'filtered': len(filtered),
        'invalids': len(invalids)
    }
    out_stats = str(p.with_name(p.stem + '_filter_stats' + p.suffix))
    write_json(out_filtered, filtered)
    write_json(out_invalids, invalids)
    write_json(out_stats, stats)
    print(f"filtered={len(filtered)} invalids={len(invalids)} output={out_filtered} invalids_out={out_invalids} stats={out_stats}")

def main():
    ap = argparse.ArgumentParser(description='Filter invalid score_result samples')
    ap.add_argument('--input', required=True)
    args = ap.parse_args()
    run(args.input)

if __name__ == '__main__':
    main()

