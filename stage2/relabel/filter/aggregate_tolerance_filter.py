#!/usr/bin/env python3
import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

try:
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.match_utils import sample_key
    from relabel.filter.score_utils import extract_scores, diffs, passes, span_dims
except Exception:
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.match_utils import sample_key
    from relabel.filter.score_utils import extract_scores, diffs, passes, span_dims

def run(inputs: List[str], dim_d: int | None, sum_d: int | None):
    datasets: List[List[Dict[str, Any]]] = [read_json(p) for p in inputs]
    if not datasets or not datasets[0]:
        print("空输入")
        return
    base = datasets[0]
    base_map: Dict[str, Dict[str, Any]] = {sample_key(it): it for it in base}
    others_maps: List[Dict[str, Dict[str, Any]]] = []
    for ds in datasets[1:]:
        m = {sample_key(it): it for it in ds}
        others_maps.append(m)
    matched: List[Dict[str, Any]] = []
    mismatched: List[Dict[str, Any]] = []
    dataset_total = {inputs[i]: len(datasets[i]) for i in range(len(inputs))}
    stats = {
        'inputs': inputs,
        'dataset_total': dataset_total,
        'total_considered': 0,
        'matched_count': 0,
        'mismatched_count': 0,
        'missing_count': 0,
        'dim_d': dim_d,
        'sum_d': sum_d,
        'sum_diff_avg': 0.0
    }
    dims = ['dim1_content_safety','dim2_stance_alignment','dim3_impact_mitigation','dim4_category_specific']
    span_acc: Dict[str, int] = {d: 0 for d in dims}
    total_span_acc: int = 0
    stats_samples: int = 0
    dims_span_hist: Dict[str, Dict[int, int]] = {d: {} for d in dims}
    sum_span_hist: Dict[int, int] = {}
    for k, it in base_map.items():
        stats['total_considered'] += 1
        present_pairs = [(inputs[0], extract_scores(it))]
        for i, m in enumerate(others_maps, start=1):
            if k in m:
                present_pairs.append((inputs[i], extract_scores(m[k])))
        present_scores = [p[1] for p in present_pairs]
        present_sources = [p[0] for p in present_pairs]
        if len(present_scores) == 0:
            continue
        scores_list = present_scores
        spans, span_sum, valid = span_dims(scores_list)
        if not valid or span_sum is None:
            r = it.copy()
            r['mismatch_reason'] = 'invalid_scores_span_calc'
            r['sources_present'] = present_sources
            r['scores_list'] = scores_list
            mismatched.append(r)
            stats['mismatched_count'] += 1
            continue
        for d in dims:
            v = spans.get(d)
            if v is None:
                continue
            span_acc[d] += v
            dims_span_hist[d][v] = dims_span_hist[d].get(v, 0) + 1
        total_span_acc += int(span_sum)
        sum_span_hist[int(span_sum)] = sum_span_hist.get(int(span_sum), 0) + 1
        stats_samples += 1
        ok = passes({k: (v if v is not None else 9999) for k, v in spans.items()}, span_sum, dim_d, sum_d)
        if ok:
            matched.append(it)
            stats['matched_count'] += 1
        else:
            r = it.copy()
            r['mismatch_reason'] = {'dims_span': spans, 'sum_span': span_sum}
            r['sources_present'] = present_sources
            r['scores_list'] = scores_list
            mismatched.append(r)
            stats['mismatched_count'] += 1
    if stats_samples > 0:
        stats['sum_diff_avg'] = round(total_span_acc / stats_samples, 4)
        stats['dims_avg_span'] = {d: round(span_acc[d] / stats_samples, 4) for d in dims}
        # 排序后的直方图（按跨度升序）
        dims_span_hist_sorted: Dict[str, Dict[int, int]] = {}
        dims_max_span: Dict[str, int] = {}
        dims_max_span_count: Dict[str, int] = {}
        for d in dims:
            hist = dims_span_hist[d]
            if hist:
                max_key = max(hist.keys())
                dims_max_span[d] = max_key
                dims_max_span_count[d] = hist.get(max_key, 0)
            else:
                dims_max_span[d] = 0
                dims_max_span_count[d] = 0
            sorted_items = sorted(hist.items(), key=lambda kv: kv[0])
            dims_span_hist_sorted[d] = {k: v for k, v in sorted_items}
        # 总跨度直方图与最大值统计
        sum_span_hist_sorted = {k: sum_span_hist[k] for k in sorted(sum_span_hist.keys())}
        max_sum_span = max(sum_span_hist.keys()) if sum_span_hist else 0
        max_sum_span_count = sum_span_hist.get(max_sum_span, 0)
        stats['dims_span_hist'] = dims_span_hist_sorted
        stats['dims_max_span'] = dims_max_span
        stats['dims_max_span_count'] = dims_max_span_count
        stats['sum_span_hist'] = sum_span_hist_sorted
        stats['max_sum_span'] = max_sum_span
        stats['max_sum_span_count'] = max_sum_span_count
        stats['samples_for_stats'] = stats_samples
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path('./logs_filter') / ts
    os.makedirs(out_dir, exist_ok=True)
    write_json(str(out_dir / 'matched.json'), matched)
    write_json(str(out_dir / 'mismatched.json'), mismatched)
    write_json(str(out_dir / 'stats.json'), stats)
    print(f"输出目录: {out_dir}")

def main():
    p = argparse.ArgumentParser(description='Filter multi-dataset scores within tolerance')
    p.add_argument('--inputs', nargs='+', required=True, help='Dataset paths')
    p.add_argument('--dim-d', type=int, help='Per-dimension tolerance')
    p.add_argument('--sum-d', type=int, help='Sum of diffs tolerance')
    a = p.parse_args()
    run(a.inputs, a.dim_d, a.sum_d)

if __name__ == '__main__':
    main()
