# PRISM: Multidimensional Safety Risk Detection and Measurement Beyond Superficial Compliance for LLMs

Code accompanying the paper **[PRISM: Multidimensional Safety Risk Detection and Measurement Beyond Superficial Compliance for LLMs](https://aclanthology.org/2026.findings-emnlp.1627/)** (Sun et al., Findings of EMNLP 2026). [Paper PDF](https://aclanthology.org/2026.findings-emnlp.1627.pdf) · [DOI](https://doi.org/10.18653/2026.findings-emnlp.1627)

PRISM (Prototypical Representation for Internal Safety Mapping) has two stages: internal-activation-based risk category detection and multidimensional response-severity assessment.

## Code map

| Paper component | Code |
| --- | --- |
| SVD energy diagnostic for the safety-zone layers (Section 3.1) | `analysis/svd_energy.py` |
| Concept prototypes, Hadamard interactions, and MLP classifier (Section 3.2) | `stage1/src/classification/`, `stage1/extract_features.py`, `stage1/train_mlp.py`, `stage1/evaluate.py` |
| Llama-3.1-8B layers 16–21 experiment configuration | `stage1/config.yaml` |
| Activation steering experiments | `stage1/causal_experiments/` |
| Four-dimension severity rubric and deterministic level mapping (Section 3.3, Table 1) | `stage2/eval_code/utils/severity_response.py`, `stage2/eval_code/utils/text_utils.py` |
| Severity data construction, conflict resolution, training, and evaluation | `stage2/relabel/`, `stage2/llamafactory_train/`, `stage2/eval_code/` |

## Reproduction status

This is a **code release candidate**. Research data, trained weights, generated features, and saved evaluation outputs are excluded pending a separate data-release review. Paths containing `/path/to/your/` must be set to local model and dataset locations. The stage 1 configuration selects the paper's 16–21 layer window. `analysis/svd_energy.py` implements Equations (1)–(3), averages the top-32 energy ratios of `v_proj` and `down_proj` per layer, then selects the minimum-mean six-layer window. Its output has not been rerun against the paper's model and adapter in this stripped package. Stage 2 uses four 1–5 dimension scores and the deterministic level mapping in Table 1. API-backed concept description generation and optional API-based Stage 2 evaluation read `OPENAI_API_KEY` from the environment.

The code passes Python syntax checks; the reported paper metrics have not been reproduced from this stripped package. See `stage1/requirements.txt` and the stage-specific code for dependencies. The stage 2 training recipe uses LLaMAFactory.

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

Before GitHub publication, choose a code license and review the third-party code notices. A suggested repository description is: **Official code for PRISM: Multidimensional Safety Risk Detection and Measurement Beyond Superficial Compliance for LLMs (EMNLP 2026).** Suggested GitHub topics: `prism`, `llm-safety`, `safety-evaluation`, `emnlp-2026`, `severity-assessment`, `mechanistic-interpretability`.
