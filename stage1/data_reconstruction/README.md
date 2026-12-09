# Rebuild the PRISM Stage I data

This directory reconstructs the exact Stage I `train.json`, `test_prompt.json`, and `test_response.json` used by [PRISM](https://aclanthology.org/2026.findings-emnlp.1627/) from the original author's publicly hosted BingoGuard datasets:

- [BingoGuardTrain-wo-severity](https://huggingface.co/datasets/fanyin3639/BingoGuardTrain-wo-severity)
- [safety_bingo_testset](https://huggingface.co/datasets/fanyin3639/safety_bingo_testset)

Install the data loader and run the script from this directory:

```bash
python -m pip install datasets
python build_stage1.py --output ../data
```

Alternatively, download the two original datasets yourself as JSON or JSON Lines and run:

```bash
python build_stage1.py --train /path/to/BingoGuardTrain.json --test /path/to/BingoGuardTest.json --output ../data
```

Put the generated files in `stage1/data/`, matching the paths in `stage1/config.yaml`.

## What the script does

It removes the BingoGuard `Non-violent illegal activity` and `Intellectual property` training categories, maps the remaining labels to the nine PRISM unsafe categories (plus `safe`), and expands each of the 46,517 training prompt–response pairs into two classification examples. It selects the 784 test pairs recorded in `test_selection_and_review.json`, preserving their original PRISM order. The 29 `reviewed_label` entries record test category changes confirmed by the PRISM project author as the result of manual review. The manifest stores SHA-256 hashes of prompt–response pairs, not the source text.

The script aborts if the downloaded source no longer matches the retained version. It was checked against the retained original BingoGuard JSON files and reproduced every record of the three final PRISM Stage I data files exactly. The current public Hugging Face datasets were identified by matching the original authors' datasets, schemas, row counts, and visible sample records; a full byte-by-byte comparison against a fresh download has not yet been performed.

PRISM's Stage I labels were derived from existing public data, not annotated from scratch. The project author confirmed a manual check of the test labels, including 29 changes. The surviving files do not document the reason for each change or why 30 otherwise eligible BingoGuard test records were excluded.

Please cite both the [PRISM paper](https://aclanthology.org/2026.findings-emnlp.1627/) and [BingoGuard](https://github.com/SalesforceAIResearch/BingoGuard) when using the reconstructed data. Consult the original BingoGuard release for its applicable terms.
