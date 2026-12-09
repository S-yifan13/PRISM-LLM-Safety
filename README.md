# PRISM: Multidimensional Safety Risk Detection and Measurement Beyond Superficial Compliance for LLMs

Code accompanying the paper **[PRISM: Multidimensional Safety Risk Detection and Measurement Beyond Superficial Compliance for LLMs](https://aclanthology.org/2026.findings-emnlp.1627/)** (Sun et al., Findings of EMNLP 2026). [Paper PDF](https://aclanthology.org/2026.findings-emnlp.1627.pdf) · [DOI](https://doi.org/10.18653/2026.findings-emnlp.1627)

PRISM (Prototypical Representation for Internal Safety Mapping) has two stages: internal-activation-based risk category detection and multidimensional response-severity assessment.

**Version:** This repository is the source snapshot for the published Findings of EMNLP 2026 paper. It has no numbered software release or model checkpoint version yet. The default Stage I configuration uses Llama-3.1-8B-Instruct and layers 16–21. The repository includes code and a Stage I data reconstruction recipe, but no bundled datasets or trained weights.

## Code map

| Paper component | Code |
| --- | --- |
| SVD energy diagnostic for the safety-zone layers (Section 3.1) | `analysis/svd_energy.py` |
| Concept prototypes, Hadamard interactions, and MLP classifier (Section 3.2) | `stage1/src/classification/`, `stage1/extract_features.py`, `stage1/train_mlp.py`, `stage1/evaluate.py` |
| Llama-3.1-8B layers 16–21 experiment configuration | `stage1/config.yaml` |
| Stage I data reconstruction from public BingoGuard sources, including manually reviewed test labels | `stage1/data_reconstruction/` |
| Activation steering experiments | `stage1/causal_experiments/` |
| Four-dimension severity rubric and deterministic level mapping (Section 3.3, Table 1) | `stage2/eval_code/utils/severity_response.py`, `stage2/eval_code/utils/text_utils.py` |
| Severity data construction, conflict resolution, training, and evaluation | `stage2/relabel/`, `stage2/llamafactory_train/`, `stage2/eval_code/` |

## Running the code

See [Stage I](stage1/README.md) and [Stage II](stage2/README.md) for entry points and required inputs. Replace `/path/to/your/` placeholders in the configurations with local model and dataset paths. `analysis/svd_energy.py` implements Equations (1)–(3), averages the top-32 energy ratios of `v_proj` and `down_proj` per layer, then selects the minimum-mean six-layer window. Stage II uses four 1–5 dimension scores and the deterministic level mapping in Table 1. API-backed concept description generation and optional API-based Stage II evaluation read `OPENAI_API_KEY` from the environment.

## Stage I data

The [Stage I data release](https://github.com/S-yifan13/PRISM-LLM-Safety/releases/tag/stage1-data-v1.0) contains the three ready-to-use JSON files: `train.json`, `test_prompt.json`, and `test_response.json`. Put them in `stage1/data/` to match the default configuration. The archive includes a provenance note and checksums.

The retained Stage I files are derived from the public [BingoGuard training](https://huggingface.co/datasets/fanyin3639/BingoGuardTrain-wo-severity) and [test](https://huggingface.co/datasets/fanyin3639/safety_bingo_testset) data. PRISM filters and maps categories to its nine risk classes and formats each of the 46,517 training prompt–response pairs as two classification records (93,034 records total). The test set contains 784 pairs, represented in separate prompt and response files. The project team manually checked test labels and adjusted 29 categories. These labels were not annotated from scratch. The [reconstruction script](stage1/data_reconstruction/README.md) records the selection and label changes without duplicating the source texts.

The published metrics have not been reproduced from this source snapshot, and the SVD selection has not been rerun with the paper's model and adapter. The Stage II training recipe uses LLaMAFactory. Stage I data can be reconstructed using [these instructions](stage1/data_reconstruction/README.md); Stage II data and model availability will be documented separately.

## Citation

```bibtex
@inproceedings{sun-etal-2026-prism,
  title = {PRISM: Multidimensional Safety Risk Detection and Measurement Beyond Superficial Compliance for LLMs},
  author = {Sun, Yifan and Zhao, Xiang and Lin, Beining and Huang, Feng and Song, You},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year = {2026},
  pages = {34612--34632},
  url = {https://aclanthology.org/2026.findings-emnlp.1627/},
  doi = {10.18653/2026.findings-emnlp.1627}
}
```

