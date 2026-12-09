# Stage I: categorical risk identification

This directory contains the paper-aligned Llama-3.1-8B configuration for layers 16–21. The configuration defines nine unsafe categories plus `safe`, five descriptions per unsafe category, last-token concept prototypes, Hadamard interactions, and the MLP classifier.

Set model and data paths in `config.yaml`, then run the four entry points in order from this directory:

```bash
python extract_features.py --config config.yaml
python extract_test_features.py --config config.yaml
python train_mlp.py --config config.yaml
python evaluate.py --config config.yaml
```

The input JSON files can be rebuilt from the original authors' public BingoGuard datasets with [the Stage I data reconstruction recipe](data_reconstruction/README.md). LoRA weights are not in this code package. `causal_experiments/` holds the activation steering scripts from the paper's analysis. See `../analysis/svd_energy.py` for the safety-zone diagnostic.
