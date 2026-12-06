#!/usr/bin/env python3
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

try:
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.score_utils import extract_scores
except Exception:
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.score_utils import extract_scores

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

def majority_vote(values: List[int]) -> int:
    if not values:
        return 0
    counts: Dict[int, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    max_count = max(counts.values())
    winners = sorted([v for v, c in counts.items() if c == max_count])
    # tie-breaker: pick median of all values
    if len(winners) == 1:
        return winners[0]
    sorted_vals = sorted(values)
    return sorted_vals[len(sorted_vals)//2]

def vote_group(paths: List[str], dim_min: int, dim_d: int, sum_min: int, sum_d: int, key_mode: str, exclude_keys: set[str] | None = None) -> Dict[str, Any]:
    datasets: List[List[Dict[str, Any]]] = [read_json(p) for p in paths]
    maps: List[Dict[str, Dict[str, Any]]] = []
    for ds in datasets:
        maps.append({make_key(it, key_mode): it for it in ds})
    base_map = maps[0]
    dims = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    results: List[Dict[str, Any]] = []
    considered = 0
    selected = 0
    skipped_by_exclude = 0
    for k, it in base_map.items():
        if exclude_keys and k in exclude_keys:
            skipped_by_exclude += 1
            continue
        # collect present scores across datasets
        per_dim_vals: Dict[str, List[int]] = {d: [] for d in dims}
        for m in maps:
            if k not in m:
                continue
            sc = extract_scores(m[k])
            for d in dims:
                v = sc.get(d)
                if v is None:
                    continue
                try:
                    per_dim_vals[d].append(int(v))
                except Exception:
                    pass
        # compute spans
        spans: Dict[str, int] = {}
        sum_span = 0
        valid_dims = True
        for d in dims:
            vals = per_dim_vals[d]
            if not vals:
                valid_dims = False
                break
            span = max(vals) - min(vals)
            spans[d] = span
            sum_span += span
        if not valid_dims:
            continue
        considered += 1
        dims_ok = all(spans[d] >= dim_min and spans[d] <= dim_d for d in dims)
        sum_ok = (sum_span >= sum_min and sum_span <= sum_d)
        if not (dims_ok and sum_ok):
            continue
        # majority vote per dim
        voted: Dict[str, int] = {d: majority_vote(per_dim_vals[d]) for d in dims}
        total_score = sum(voted.values())
        out_item = it.copy()
        out_item['vote_result'] = {
            'voted_scores': voted,
            'total_score': total_score,
            'spans': spans,
            'sum_span': sum_span,
            'sources_present': sum(1 for m in maps if k in m)
        }
        results.append(out_item)
        selected += 1
    stats = {
        'inputs': paths,
        'dim_min': dim_min,
        'dim_d': dim_d,
        'sum_min': sum_min,
        'sum_d': sum_d,
        'base_total': len(base_map),
        'selected_count': selected,
        'considered_count': considered,
        'skipped_by_exclude': skipped_by_exclude,
        'key_mode': key_mode
    }
    return {'results': results, 'stats': stats}

def main():
    ap = argparse.ArgumentParser(description='Run majority vote across datasets within span thresholds')
    ap.add_argument('--list', default='datasets/new/ds_list.json')
    ap.add_argument('--group', choices=['test','train','both'], default='both')
    ap.add_argument('--dim-min', type=int, required=True)
    ap.add_argument('--dim-d', type=int, required=True)
    ap.add_argument('--sum-min', type=int, required=True)
    ap.add_argument('--sum-d', type=int, required=True)
    ap.add_argument('--out-dir', default='datasets/new/multi_train/02vote')
    ap.add_argument('--key-mode', choices=['prompt_response','prompt','prompt_loose','prompt_response_loose','prompt_no_ws','prompt_response_no_ws'], default='prompt_response')
    ap.add_argument('--exclude', nargs='*', help='JSON files whose items to exclude by key')
    args = ap.parse_args()

    with open(args.list, 'r', encoding='utf-8') as f:
        conf = json.load(f)
    out_dir = Path(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    def load_exclude_keys(files: List[str] | None) -> set[str]:
        s: set[str] = set()
        if not files:
            return s
        for fp in files:
            try:
                ds = read_json(fp)
                for it in ds:
                    s.add(make_key(it, args.key_mode))
            except Exception:
                pass
        return s

    def do_group(name: str, paths: List[str]):
        exclude_keys = load_exclude_keys(args.exclude)
        res = vote_group(paths, args.dim_min, args.dim_d, args.sum_min, args.sum_d, args.key_mode, exclude_keys)
        base_name = f"vote_{name}"
        write_json(str(out_dir / f"{base_name}_results.json"), res['results'])
        write_json(str(out_dir / f"{base_name}_stats.json"), res['stats'])
        print(f"写入: {out_dir / (base_name + '_results.json')} | {out_dir / (base_name + '_stats.json')}")

    if args.group in ('both','test'):
        do_group('test', conf.get('test', []))
    if args.group in ('both','train'):
        do_group('train', conf.get('train', []))

if __name__ == '__main__':
    main()

