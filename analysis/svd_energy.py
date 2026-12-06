"""PRISM Section 3.1: LoRA-adjusted SVD energy and six-layer localization.

Run with the same base model and LoRA adapter used for Stage I. The output
contains per-matrix E_32, their per-layer mean, and the minimum-mean window.
"""

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM


TARGET = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:self_attn\.(v_proj)|mlp\.(down_proj))$")


def effective_weight(module):
    """W' = W + (alpha / r) BA for the active default LoRA adapter."""
    base = getattr(module, "base_layer", module)
    weight = base.weight.detach().to(torch.float32)
    if not hasattr(module, "lora_A"):
        return weight
    if "default" not in module.lora_A:
        raise ValueError("Expected the default LoRA adapter")
    a = module.lora_A["default"].weight.detach().to(torch.float32)
    b = module.lora_B["default"].weight.detach().to(torch.float32)
    scale = module.scaling["default"]
    return weight + (b @ a) * scale


def topk_energy(weight, k=32):
    """Equation (3): sum of squared top-k singular values / total energy."""
    singular = torch.linalg.svdvals(weight)
    if singular.numel() < k:
        raise ValueError(f"Matrix has only {singular.numel()} singular values; k={k}")
    squared = singular.square()
    total = squared.sum()
    if total <= 0:
        raise ValueError("Zero-energy weight matrix")
    return (squared[:k].sum() / total).item()


def select_window(per_layer, size=6):
    """Mean E across Wv and Wdown, then select the minimum six-layer window."""
    layers = sorted(per_layer)
    if not layers or layers != list(range(layers[0], layers[-1] + 1)):
        raise ValueError("Layer indices must be contiguous")
    means = {}
    for layer in layers:
        values = per_layer[layer]
        if set(values) != {"v_proj", "down_proj"}:
            raise ValueError(f"Missing projection at layer {layer}: {values}")
        means[layer] = (values["v_proj"] + values["down_proj"]) / 2
    windows = [
        {"start": start, "end": start + size - 1,
         "mean_energy": sum(means[i] for i in range(start, start + size)) / size}
        for start in layers[:len(layers) - size + 1]
    ]
    if not windows:
        raise ValueError(f"Need at least {size} layers")
    return means, windows, min(windows, key=lambda item: (item["mean_energy"], item["start"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--lora-adapter", required=True)
    parser.add_argument("--output", default="analysis/svd_energy_top32.json")
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--window-size", type=int, default=6)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, args.lora_adapter)
    model.eval()
    per_layer = {}
    with torch.no_grad():
        for name, module in model.named_modules():
            match = TARGET.search(name)
            if not match:
                continue
            layer = int(match.group(1))
            projection = match.group(2) or match.group(3)
            per_layer.setdefault(layer, {})[projection] = topk_energy(
                effective_weight(module), args.top_k
            )

    means, windows, selected = select_window(per_layer, args.window_size)
    output = {
        "top_k": args.top_k,
        "window_size": args.window_size,
        "per_matrix_energy": per_layer,
        "per_layer_mean_energy": means,
        "windows": windows,
        "selected_window": selected,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Selected layers {selected['start']}–{selected['end']}; saved {path}")


if __name__ == "__main__":
    main()
