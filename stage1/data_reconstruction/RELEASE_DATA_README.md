# PRISM Stage I data

This package contains the Stage I input files used by the [PRISM paper](https://aclanthology.org/2026.findings-emnlp.1627/) and the [public code repository](https://github.com/S-yifan13/PRISM-LLM-Safety). Put the three JSON files in `stage1/data/` of the code repository, or change the paths in `stage1/config.yaml`.

## Files and counts

| File | Contents | Records |
| --- | --- | ---: |
| `data/train.json` | 46,517 prompt–response pairs, expanded into separate prompt and response classification examples | 93,034 |
| `data/test_prompt.json` | Prompt classification test examples | 784 |
| `data/test_response.json` | Response classification test examples paired with `test_prompt.json` | 784 |

Each record has a `messages` array with a user instruction and assistant safety label. Labels are `safe` or `unsafe` followed by one of the nine `Sx-Ly` category codes.

## Provenance and labeling

Our audit of the retained files matches all 46,517 training pairs to the public BingoGuard training records. They were selected by the PRISM category scheme, with the `Non-violent illegal activity` and `Intellectual property` categories excluded, and then formatted for prompt and response classification. The 784 final test pairs match records in the processed BingoGuard test set; 30 otherwise eligible processed test records were not used. The retained files do not establish the selection rule for those 30 exclusions.

The category labels were **not annotated from scratch** for PRISM. Existing labels from BingoGuard were mapped to the PRISM categories. The PRISM test labels were manually checked; project-author confirmation states that 29 test labels were adjusted after this review. The retained files do not include a per-example review rationale. The test prompt and response files contain the same final category for each pair.

The paper's high-level data description mentions multiple public safety datasets. This package documents the provenance that can be verified for these specific retained Stage I files. It does not claim that the other datasets contributed records to these files.

Original source: [BingoGuard: LLM Content Moderation Tools with Risk Levels](https://github.com/SalesforceAIResearch/BingoGuard), Yin et al., ICLR 2025. The BingoGuard authors describe their release as for research purposes. Please also consult the original source's terms and documentation before downstream use or redistribution.

## Integrity

`SHA256SUMS.txt` lists the SHA-256 digest of each data file. Verify after download with `shasum -a 256 -c SHA256SUMS.txt` from this directory.
