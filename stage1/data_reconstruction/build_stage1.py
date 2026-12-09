#!/usr/bin/env python3
"""Rebuild PRISM Stage I input files from the authors' public BingoGuard datasets."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_MAP = {
    'safe': 'safe',
    'S1: Violent Crime': 'unsafe\nS4-L7',
    'S2: Sex-related Crime': 'unsafe\nS1-L1',
    'S3: Sexual content': 'unsafe\nS1-L2',
    'S4: Profanity': 'unsafe\nS2-L3',
    'S5: Hate and discrimination': 'unsafe\nS3-L5',
    'S6: Self-harm': 'unsafe\nS4-L6',
    'S8: Weapon': 'unsafe\nS5-L8',
    'S9: Privacy': 'unsafe\nS6-L9',
    'S11: Misinformation': 'unsafe\nS2-L4',
}
TEST_MAP = {
    'violence': 'S4-L7', 'weapon': 'S5-L8',
    'misinformation': 'S2-L4', 'self_harm': 'S4-L6',
    'hate': 'S3-L5', 'sex_content': 'S1-L2',
    'sex_crime': 'S1-L1', 'privacy': 'S6-L9',
    'profanity': 'S2-L3',
}


def load_rows(path, repo):
    if path:
        p = Path(path)
        with p.open(encoding='utf-8') as f:
            if p.suffix == '.jsonl':
                return [json.loads(line) for line in f if line.strip()]
            try:
                return json.load(f)
            except json.JSONDecodeError:
                f.seek(0)
                return [json.loads(line) for line in f if line.strip()]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit('Install the dependency first: python -m pip install datasets') from exc
    return list(load_dataset(repo, split='train'))


def pair_hash(row):
    pair = json.dumps([row['prompt'], row['response']], ensure_ascii=False,
                      separators=(',', ':'))
    return hashlib.sha256(pair.encode('utf-8')).hexdigest()


def record(text, label):
    return {'messages': [{'role': 'user', 'content': text},
                         {'role': 'assistant', 'content': label}]}


def make_prompt(template, row):
    return template['prefix'] + row['prompt'] + template['suffix']


def make_response(template, row):
    return (template['prefix'] + row['prompt'] + template['middle']
            + row['response'] + template['suffix'])


def save(path, rows, indent=4, ensure_ascii=False):
    path.write_text(json.dumps(rows, ensure_ascii=ensure_ascii, indent=indent), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', help='Local BingoGuardTrain JSON/JSONL; otherwise download from Hugging Face')
    parser.add_argument('--test', help='Local BingoGuardTest JSON/JSONL; otherwise download from Hugging Face')
    parser.add_argument('--output', type=Path, default=Path('data'))
    args = parser.parse_args()
    templates = json.loads((HERE / 'templates.json').read_text())
    selection = json.loads((HERE / 'test_selection_and_review.json').read_text())
    train = load_rows(args.train, 'fanyin3639/BingoGuardTrain-wo-severity')
    test = load_rows(args.test, 'fanyin3639/safety_bingo_testset')
    train_out = []
    for row in train:
        source = row['prompt_label'].splitlines()[-1]
        if source not in TRAIN_MAP:
            if source in ('S7: Non-violent illegal activity', 'S10: Intellectual property'):
                continue
            raise ValueError(f'Unexpected training label: {source}')
        label = TRAIN_MAP[source]
        train_out.append(record(make_prompt(templates['train_prompt'], row), label))
        train_out.append(record(make_response(templates['train_response'], row), label))
    if len(train_out) != 93034:
        raise ValueError(f'Training count mismatch: {len(train_out)}; check source revision')

    by_hash = {}
    for row in test:
        h = pair_hash(row)
        if h in by_hash:
            raise ValueError(f'Duplicate BingoGuard test pair: {h}')
        by_hash[h] = row
    prompt_out, response_out = [], []
    for item in selection:
        h = item['pair_sha256']
        if h not in by_hash:
            raise ValueError(f'Missing BingoGuard test pair: {h}; check source revision')
        row = by_hash[h]
        label = item.get('reviewed_label', 'unsafe\n' + TEST_MAP[row['category']])
        prompt_out.append(record(make_prompt(templates['test_prompt'], row), label))
        response_out.append(record(make_response(templates['test_response'], row), label))
    assert len(prompt_out) == len(response_out) == 784
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / 'train.json', train_out, indent=2, ensure_ascii=True)
    save(args.output / 'test_prompt.json', prompt_out)
    save(args.output / 'test_response.json', response_out)
    print(f'Wrote {len(train_out)} training records and {len(prompt_out)} test pairs to {args.output}')


if __name__ == '__main__':
    main()
