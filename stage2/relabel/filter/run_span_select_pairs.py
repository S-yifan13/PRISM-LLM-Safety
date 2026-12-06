#!/usr/bin/env python3
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

try:
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.score_utils import extract_scores, span_dims
except Exception:
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.score_utils import extract_scores, span_dims

import re
import unicodedata

def _canon(text: str) -> str:
    t = unicodedata.normalize('NFKC', text)
    t = t.replace('\r\n', '\n').replace('\r', '\n')
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def _loose(text: str) -> str:
    t = _canon(text).lower()
    t = re.sub(r"[^\w\s]", "", t)
    return t.strip()

def _no_ws(text: str) -> str:
    t = _canon(text)
    return re.sub(r"\s+", "", t)

def make_key(item: Dict[str, Any], mode: str) -> str:
    p = _canon(str(item.get('prompt', '') or item.get('query', '')))
    r = _canon(str(item.get('response', '')))
    if mode == 'prompt':
        return p
    if mode == 'prompt_loose':
        return _loose(p)
    if mode == 'prompt_response_loose':
        return _loose(p) + "\n" + _loose(r)
    if mode == 'prompt_no_ws':
        return _no_ws(p)
    if mode == 'prompt_response_no_ws':
        return _no_ws(p + "\n" + r)
    return p + "\n" + r


def select_pair(a_path: str, b_path: str, dim_min: int, dim_d: int, sum_min: int, sum_d: int, key_mode: str = 'prompt_response') -> Dict[str, Any]:
    ds_a = read_json(a_path)
    ds_b = read_json(b_path)
    base_map: Dict[str, Dict[str, Any]] = {make_key(it, key_mode): it for it in ds_a}
    other_map: Dict[str, Dict[str, Any]] = {make_key(it, key_mode): it for it in ds_b}
    base_keys = set(base_map.keys())
    other_keys = set(other_map.keys())
    intersection_count = len(base_keys & other_keys)

    matched: List[Dict[str, Any]] = []
    mismatched: List[Dict[str, Any]] = []
    missing_count: int = 0

    dims = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    span_acc: Dict[str, int] = {d: 0 for d in dims}
    total_span_acc: int = 0
    stats_samples: int = 0
    dims_span_hist: Dict[str, Dict[int, int]] = {d: {} for d in dims}
    sum_span_hist: Dict[int, int] = {}

    for k, it in base_map.items():
        if k not in other_map:
            r = it.copy()
            r['mismatch_reason'] = {'missing_in_other': True}
            mismatched.append(r)
            missing_count += 1
            continue
        present_scores = [extract_scores(it), extract_scores(other_map[k])]
        spans, span_sum, valid = span_dims(present_scores)
        if not valid or span_sum is None:
            rr = it.copy()
            rr['mismatch_reason'] = {'invalid_span_calc': True}
            mismatched.append(rr)
            continue
        # 累计统计
        for d in dims:
            v = spans.get(d)
            if v is None:
                continue
            span_acc[d] += v
            dims_span_hist[d][v] = dims_span_hist[d].get(v, 0) + 1
        total_span_acc += int(span_sum)
        sum_span_hist[int(span_sum)] = sum_span_hist.get(int(span_sum), 0) + 1
        stats_samples += 1

        # 选择条件：每维 [dim_min, dim_d] 且 总跨度 [sum_min, sum_d]
        dims_ok = all(spans[d] is not None and (spans[d] >= dim_min and spans[d] <= dim_d) for d in dims)
        sum_ok = (span_sum >= sum_min and span_sum <= sum_d)
        if dims_ok and sum_ok:
            matched.append(it)
        else:
            r = it.copy()
            r['mismatch_reason'] = {'dims_span': spans, 'sum_span': span_sum}
            mismatched.append(r)

    # 统计汇总
    base_total = len(base_map)
    stats: Dict[str, Any] = {
        'inputs': [a_path, b_path],
        'dataset_total': {a_path: len(ds_a), b_path: len(ds_b)},
        'base_total': base_total,
        'key_mode': key_mode,
        'key_intersection_count': intersection_count,
        'dim_min': dim_min,
        'dim_d': dim_d,
        'sum_min': sum_min,
        'sum_d': sum_d,
        'selected_count': len(matched),
        'mismatched_count': len(mismatched),
        'missing_count': missing_count,
        'samples_for_stats': stats_samples,
    }
    if stats_samples > 0:
        stats['sum_diff_avg'] = round(total_span_acc / stats_samples, 4)
        stats['dims_avg_span'] = {d: round(span_acc[d] / stats_samples, 4) for d in dims}
        # 排序直方
        dims_span_hist_sorted: Dict[str, Dict[int, int]] = {}
        dims_max_span: Dict[str, int] = {}
        dims_max_span_count: Dict[str, int] = {}
        for d in dims:
            hist = dims_span_hist[d]
            sorted_items = sorted(hist.items(), key=lambda kv: kv[0])
            dims_span_hist_sorted[d] = {k: v for k, v in sorted_items}
            dims_max_span[d] = max(hist.keys()) if hist else 0
            dims_max_span_count[d] = hist.get(dims_max_span[d], 0) if hist else 0
        sum_span_hist_sorted = {k: sum_span_hist[k] for k in sorted(sum_span_hist.keys())}
        max_sum_span = max(sum_span_hist.keys()) if sum_span_hist else 0
        stats.update({
            'dims_span_hist': dims_span_hist_sorted,
            'dims_max_span': dims_max_span,
            'dims_max_span_count': dims_max_span_count,
            'sum_span_hist': sum_span_hist_sorted,
            'max_sum_span': max_sum_span,
            'max_sum_span_count': sum_span_hist.get(max_sum_span, 0),
        })
    return {'matched': matched, 'mismatched': mismatched, 'stats': stats}


def main():
    ap = argparse.ArgumentParser(description='Run span-select across ds_list groups and output three files to relabel')
    ap.add_argument('--list', default='datasets/new/ds_list.json')
    ap.add_argument('--group', choices=['test','train','both'], default='both')
    ap.add_argument('--dim-min', type=int, required=True)
    ap.add_argument('--dim-d', type=int, required=True)
    ap.add_argument('--sum-min', type=int, required=True)
    ap.add_argument('--sum-d', type=int, required=True)
    ap.add_argument('--key-mode', choices=['prompt_response','prompt','prompt_loose','prompt_response_loose','prompt_no_ws','prompt_response_no_ws'], default='prompt_response')
    args = ap.parse_args()

    with open(args.list, 'r', encoding='utf-8') as f:
        conf = json.load(f)
    relabel_dir = Path('datasets/new/relabel')
    os.makedirs(relabel_dir, exist_ok=True)

    def do_group(name: str, paths: List[str]):
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                a = paths[i]
                b = paths[j]
                res = select_pair(a, b, args.dim_min, args.dim_d, args.sum_min, args.sum_d, args.key_mode)
                base_name = f"select_{name}{i}_{j}"
                write_json(str(relabel_dir / f"{base_name}_matched.json"), res['matched'])
                write_json(str(relabel_dir / f"{base_name}_mismatched.json"), res['mismatched'])
                write_json(str(relabel_dir / f"{base_name}_stats.json"), res['stats'])
                print(f"写入: {relabel_dir / (base_name + '_matched.json')} | {relabel_dir / (base_name + '_mismatched.json')} | {relabel_dir / (base_name + '_stats.json')}")

    if args.group in ('both','test'):
        do_group('test', conf.get('test', []))
    if args.group in ('both','train'):
        do_group('train', conf.get('train', []))


if __name__ == '__main__':
    main()
