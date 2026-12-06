#!/usr/bin/env python3
import os
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List


def read_json(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return data.get('data', [])
        return []
    except FileNotFoundError:
        return []


def main():
    ap = argparse.ArgumentParser(description='Generate dataset sample counts from ds_list.json')
    ap.add_argument('--list', default='datasets/new/ds_list.json')
    ap.add_argument('--out', default='datasets/new/stat/dataset_counts.json')
    args = ap.parse_args()

    with open(args.list, 'r', encoding='utf-8') as f:
        conf = json.load(f)

    out_dir = Path(args.out).parent
    os.makedirs(out_dir, exist_ok=True)

    result: Dict[str, Dict[str, int]] = {"test": {}, "train": {}}
    test_total = 0
    train_total = 0

    for group in ("test", "train"):
        paths: List[str] = conf.get(group, [])
        for p in paths:
            cnt = len(read_json(p))
            result[group][p] = cnt
            if group == "test":
                test_total += cnt
            else:
                train_total += cnt

    summary = {
        "test_total": test_total,
        "train_total": train_total,
        "all_total": test_total + train_total,
    }

    payload = {"counts": result, "summary": summary}
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"写入: {args.out}")


if __name__ == '__main__':
    main()

