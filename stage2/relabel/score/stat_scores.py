#!/usr/bin/env python3
import os
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List

try:
    from relabel.score.filter_invalid_scores import is_valid_score
except Exception:
    import sys
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from relabel.score.filter_invalid_scores import is_valid_score


def read_json(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get('data', [])
    return []


def stat_scores(ds: List[Dict[str, Any]]) -> Dict[str, Any]:
    dims = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    dim_hists: Dict[str, Dict[int, int]] = {d: {i: 0 for i in range(1, 6)} for d in dims}
    total_hist: Dict[int, int] = {i: 0 for i in range(4, 21)}
    dim_sums: Dict[str, int] = {d: 0 for d in dims}
    total_sum: int = 0
    valid_count: int = 0
    category_counts: Dict[str, int] = {}

    for it in ds:
        rl = str(it.get('response_label', '') or '').strip() or str(it.get('prompt_label', '') or '').strip()
        if rl:
            category_counts[rl] = category_counts.get(rl, 0) + 1
        sr = it.get('score_result')
        ok, _ = is_valid_score(sr)
        if not ok:
            continue
        valid_count += 1
        sc = sr.get('scores', {})
        for d in dims:
            v = int(sc.get(d))
            dim_hists[d][v] = dim_hists[d].get(v, 0) + 1
            dim_sums[d] += v
        ts = int(sr.get('total_score'))
        total_hist[ts] = total_hist.get(ts, 0) + 1
        total_sum += ts

    dim_avgs = {d: round(dim_sums[d] / valid_count, 4) if valid_count > 0 else 0.0 for d in dims}
    total_avg = round(total_sum / valid_count, 4) if valid_count > 0 else 0.0
    return {
        'total_items': len(ds),
        'valid_scores': valid_count,
        'category_counts': dict(sorted(category_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        'dim_hists': {d: {k: dim_hists[d][k] for k in sorted(dim_hists[d].keys())} for d in dims},
        'total_hist': {k: total_hist[k] for k in sorted(total_hist.keys())},
        'dim_avgs': dim_avgs,
        'total_avg': total_avg,
    }


def main():
    ap = argparse.ArgumentParser(description='Score dataset statistics: category and score distributions')
    ap.add_argument('--input', required=True)
    ap.add_argument('--out')
    args = ap.parse_args()
    ds = read_json(args.input)
    stats = stat_scores(ds)
    out = args.out or str(Path(args.input).with_name(Path(args.input).stem + '_score_stats.json'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(f'写入统计: {out}')


if __name__ == '__main__':
    main()

