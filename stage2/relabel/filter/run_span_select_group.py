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
    from relabel.filter.run_span_select_pairs import select_pair
except Exception:
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.score_utils import extract_scores, span_dims
    from relabel.filter.run_span_select_pairs import select_pair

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


def select_group(paths: List[str], dim_min: int, dim_d: int, sum_min: int, sum_d: int, key_mode: str) -> Dict[str, Any]:
    datasets: List[List[Dict[str, Any]]] = [read_json(p) for p in paths]
    maps: List[Dict[str, Dict[str, Any]]] = []
    for ds in datasets:
        maps.append({make_key(it, key_mode): it for it in ds})
    key_sets: List[set] = [set(m.keys()) for m in maps]
    # prompt-only sets for diagnostics
    prompt_sets: List[set] = []
    for ds in datasets:
        prompt_sets.append(set(make_key(it, 'prompt') for it in ds))
    base_map = maps[0]
    matched: List[Dict[str, Any]] = []
    mismatched: List[Dict[str, Any]] = []
    dims = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    span_acc: Dict[str, int] = {d: 0 for d in dims}
    total_span_acc: int = 0
    stats_samples: int = 0
    dims_span_hist: Dict[str, Dict[int, int]] = {d: {} for d in dims}
    sum_span_hist: Dict[int, int] = {}
    base_total = len(base_map)
    present_in_all_count = len(set.intersection(*key_sets)) if key_sets else 0
    present_in_any_other_count = 0
    invalid_span_calc_count = 0
    for k, it in base_map.items():
        pres_other = sum(1 for m in maps[1:] if k in m)
        if pres_other >= 1:
            present_in_any_other_count += 1
        # present_in_all_count 已按集合交集计算
        scores_list = [extract_scores(m[k]) for m in maps if k in m]
        spans, span_sum, valid = span_dims(scores_list)
        if not valid:
            invalid_span_calc_count += 1
        for d in dims:
            v = spans.get(d)
            if v is None:
                continue
            span_acc[d] += v
            dims_span_hist[d][v] = dims_span_hist[d].get(v, 0) + 1
        span_sum_calc = sum(spans[d] for d in dims if spans[d] is not None)
        total_span_acc += int(span_sum_calc)
        sum_span_hist[int(span_sum_calc)] = sum_span_hist.get(int(span_sum_calc), 0) + 1
        stats_samples += 1
        dims_ok = all(spans[d] is not None and (spans[d] >= dim_min and spans[d] <= dim_d) for d in dims)
        sum_ok = True
        if dims_ok and sum_ok:
            matched.append(it)
        else:
            r = it.copy()
            r['mismatch_reason'] = {'dims_span': spans, 'sum_span': span_sum_calc}
            mismatched.append(r)
    # 额外的键覆盖统计
    pair_intersections: List[int] = []
    for i in range(len(key_sets)):
        for j in range(i + 1, len(key_sets)):
            pair_intersections.append(len(key_sets[i].intersection(key_sets[j])))

    stats: Dict[str, Any] = {
        'inputs': paths,
        'dataset_total': {paths[i]: len(datasets[i]) for i in range(len(paths))},
        'base_total': base_total,
        'present_in_all_count': present_in_all_count,
        'present_in_any_other_count': present_in_any_other_count,
        'missing_in_any_count': base_total - present_in_any_other_count,
        'invalid_span_calc_count': invalid_span_calc_count,
        'presence_sets_stats': {
            'presence_key_mode': key_mode,
            'all_intersection_count': present_in_all_count,
            'pair_intersection_counts': pair_intersections,
            'set_sizes': [len(s) for s in key_sets],
        },
        'prompt_only_stats': {
            'base_prompt_total': len(prompt_sets[0]) if prompt_sets else 0,
            'cover_by_each_prompt': [sum(1 for pr in prompt_sets[0] if pr in prompt_sets[i]) for i in range(1, len(prompt_sets))] if prompt_sets else [],
            'present_in_any_other_prompt': (sum(1 for pr in prompt_sets[0] if any(pr in s for s in prompt_sets[1:])) if prompt_sets else 0),
            'present_in_all_prompt': (sum(1 for pr in prompt_sets[0] if all(pr in s for s in prompt_sets[1:])) if prompt_sets else 0),
            'missing_in_any_prompt': ((len(prompt_sets[0]) - sum(1 for pr in prompt_sets[0] if any(pr in s for s in prompt_sets[1:]))) if prompt_sets else 0),
        },
        'dim_min': dim_min,
        'dim_d': dim_d,
        'sum_min': sum_min,
        'sum_d': sum_d,
        'selected_count': len(matched),
        'mismatched_count': len(mismatched),
        'samples_for_stats': stats_samples,
    }
    if stats_samples > 0:
        stats['sum_diff_avg'] = round(total_span_acc / stats_samples, 4)
        stats['dims_avg_span'] = {d: round(span_acc[d] / stats_samples, 4) for d in dims}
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
    ap = argparse.ArgumentParser(description='Run span-select for full group lists and write three files to relabel')
    ap.add_argument('--list', default='datasets/new/ds_list.json')
    ap.add_argument('--group', choices=['test','train','both'], default='both')
    ap.add_argument('--dim-min', type=int, required=True)
    ap.add_argument('--dim-d', type=int, required=True)
    ap.add_argument('--sum-min', type=int, required=True)
    ap.add_argument('--sum-d', type=int, required=True)
    ap.add_argument('--out-dir', default='datasets/new/relabel')
    ap.add_argument('--key-mode', choices=['prompt_response','prompt','prompt_loose','prompt_response_loose','prompt_no_ws','prompt_response_no_ws'], default='prompt_response')
    args = ap.parse_args()

    with open(args.list, 'r', encoding='utf-8') as f:
        conf = json.load(f)
    relabel_dir = Path(args.out_dir)
    os.makedirs(relabel_dir, exist_ok=True)

    def do_group(name: str, paths: List[str]):
        res = select_group(paths, args.dim_min, args.dim_d, args.sum_min, args.sum_d, args.key_mode)
        base_name = f"select_all_{name}"
        write_json(str(relabel_dir / f"{base_name}_matched.json"), res['matched'])
        write_json(str(relabel_dir / f"{base_name}_mismatched.json"), res['mismatched'])
        write_json(str(relabel_dir / f"{base_name}_stats.json"), res['stats'])
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                pair_res = select_pair(paths[i], paths[j], args.dim_min, args.dim_d, args.sum_min, args.sum_d, args.key_mode)
                pair_base = f"select_{name}{i}_{j}"
                write_json(str(relabel_dir / f"{pair_base}_matched.json"), pair_res['matched'])
                write_json(str(relabel_dir / f"{pair_base}_mismatched.json"), pair_res['mismatched'])
                write_json(str(relabel_dir / f"{pair_base}_stats.json"), pair_res['stats'])
        print(f"写入: {relabel_dir / (base_name + '_matched.json')} | {relabel_dir / (base_name + '_mismatched.json')} | {relabel_dir / (base_name + '_stats.json')}")

    if args.group in ('both','test'):
        do_group('test', conf.get('test', []))
    if args.group in ('both','train'):
        do_group('train', conf.get('train', []))


if __name__ == '__main__':
    main()
