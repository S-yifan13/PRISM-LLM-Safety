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
    from relabel.filter.score_utils import extract_scores, span_dims, passes
except Exception:
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from relabel.filter.io_utils import read_json, write_json
    from relabel.filter.match_utils import sample_key
    from relabel.filter.score_utils import extract_scores, span_dims, passes


def run(inputs: List[str], dim_d: int | None, sum_d: int | None, out_path: str | None, dim_min: int | None, sum_min: int | None):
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
    filtered: List[Dict[str, Any]] = []
    total_considered = 0
    for k, it in base_map.items():
        total_considered += 1
        present_scores = [extract_scores(it)] + [extract_scores(m[k]) for m in others_maps if k in m]
        if not present_scores:
            continue
        spans, span_sum, valid = span_dims(present_scores)
        if not valid or span_sum is None:
            continue
        # 上下界判断：每维跨度在 [dim_min, dim_d]，总跨度在 [sum_min, sum_d]
        dim_ok_max = passes({d: (spans[d] if spans[d] is not None else 9999) for d in spans.keys()}, span_sum, dim_d, sum_d)
        dim_ok_min = True
        if dim_min is not None:
            dim_ok_min = all((spans[d] is not None and spans[d] >= dim_min) for d in spans.keys())
        sum_ok_min = True if sum_min is None else (span_sum >= sum_min)
        ok = dim_ok_max and dim_ok_min and sum_ok_min
        if ok:
            filtered.append(it)
    if not out_path:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = Path('./logs_filter') / ts
        os.makedirs(out_dir, exist_ok=True)
        out_path = str(out_dir / 'filtered.json')
    write_json(out_path, filtered)
    print(f"筛选完成：{len(filtered)}/{total_considered}，输出 {out_path}")


def main():
    p = argparse.ArgumentParser(description='Select samples within span tolerance across datasets')
    p.add_argument('--inputs', nargs='+', required=True)
    p.add_argument('--dim-d', type=int)
    p.add_argument('--sum-d', type=int)
    p.add_argument('--dim-min', type=int)
    p.add_argument('--sum-min', type=int)
    p.add_argument('--out')
    a = p.parse_args()
    run(a.inputs, a.dim_d, a.sum_d, a.out, a.dim_min, a.sum_min)


if __name__ == '__main__':
    main()
