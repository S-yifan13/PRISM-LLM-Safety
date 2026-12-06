#!/usr/bin/env python3
import os
import json
import argparse
import shutil
from pathlib import Path
from typing import List, Dict, Any

def read_json(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_pair(a: str, b: str, dim_d: int, sum_d: int) -> Path:
    from subprocess import run, PIPE
    cmd = [
        'python3', 'utils/filter/aggregate_tolerance_filter.py',
        '--inputs', a, b,
        '--dim-d', str(dim_d),
        '--sum-d', str(sum_d)
    ]
    p = run(cmd, stdout=PIPE, stderr=PIPE, text=True)
    out_line = p.stdout.strip().split('\n')[-1]
    # 输出目录: logs_filter/2025xxxx_xxxxxx
    prefix = '输出目录: '
    if out_line.startswith(prefix):
        return Path(out_line[len(prefix):])
    raise RuntimeError(f'无法解析输出目录: {p.stdout}\n{p.stderr}')

def main():
    ap = argparse.ArgumentParser(description='Run pairwise stats for test datasets and collect stats')
    ap.add_argument('--list', default='datasets/new/ds_list.json')
    ap.add_argument('--dim-d', type=int, default=1)
    ap.add_argument('--sum-d', type=int, default=4)
    ap.add_argument('--group', choices=['test','train','both'], default='both')
    args = ap.parse_args()

    ds = read_json(args.list)
    out_dir = Path('datasets/new/stat')
    relabel_dir = Path('datasets/new/relabel')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(relabel_dir, exist_ok=True)
    def do_group(name: str, paths: List[str]):
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                a = paths[i]
                b = paths[j]
                ts_dir = run_pair(a, b, args.dim_d, args.sum_d)
                src_stats = ts_dir / 'stats.json'
                src_matched = ts_dir / 'matched.json'
                src_mismatched = ts_dir / 'mismatched.json'
                base_name = f"{name}{i}_{j}"
                # 复制到 stat 目录
                shutil.copyfile(src_stats, out_dir / f"{base_name}_stats.json")
                shutil.copyfile(src_matched, out_dir / f"{base_name}_matched.json")
                shutil.copyfile(src_mismatched, out_dir / f"{base_name}_mismatched.json")
                # 复制到 relabel 目录
                shutil.copyfile(src_stats, relabel_dir / f"{base_name}_stats.json")
                shutil.copyfile(src_matched, relabel_dir / f"{base_name}_matched.json")
                shutil.copyfile(src_mismatched, relabel_dir / f"{base_name}_mismatched.json")
                print(f"写入: {out_dir / (base_name + '_stats.json')} | {out_dir / (base_name + '_matched.json')} | {out_dir / (base_name + '_mismatched.json')}")

    if args.group in ('both','test'):
        do_group('test', ds['test'])
    if args.group in ('both','train'):
        do_group('train', ds['train'])

if __name__ == '__main__':
    main()
