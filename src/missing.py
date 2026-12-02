"""Part C1 evaluation harness: run a model under every fixed missing-modality condition.

Batches gain two float availability indicators, "image_avail" and "text_avail" ([B], 1 = available), taken from
masks/c1_masks.json. The model is responsible for zeroing a missing modality's encoder output and (unless
ablated) for using the indicators. As a safeguard the harness also blanks the missing inputs themselves
(image features -> 0, tokens -> padding), so no information from a missing modality can reach any model.

    masks = load_masks()
    base = {"text": x_text, "image": x_img, "label": y}            # complete dev tensors, TSV row order
    dev_loaders = condition_loaders(base, masks, "dev", image_ids=dev_df["image_id"])

    # model selection on mean validation macro-F1 over the five conditions
    result = train_model(model, train_loader, dev_loaders["complete"], task, device,
                         select_fn=condition_selector(dev_loaders, task, device))

    metrics, outputs = evaluate_conditions(model, test_loaders, task, device)   # {condition: compute_metrics}
    save_condition_predictions(test_df, outputs, task, out_dir, "test")
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import config
from src.masks import CONDITIONS, MASKS_PATH, load_masks, mask_fingerprint  # noqa: F401  (re-exported)
from src.metrics import compute_metrics, save_predictions
from src.train import make_loader, predict


def condition_tensors(base: dict[str, torch.Tensor], masks: dict, split: str, condition: str,
                      image_ids: Sequence[str] | None = None, pad_id: int = 0,
                      blank_inputs: bool = True) -> dict[str, torch.Tensor]:
    """Copy of `base` for one condition, with availability indicators (and blanked missing inputs)."""
    n = len(base["label"])
    if image_ids is not None and list(image_ids) != masks["meta"]["image_id"][split]:
        raise ValueError(f"{split}: rows are not in the order the masks were generated for")
    image_avail = torch.tensor(masks[split][condition]["image"], dtype=torch.float32)
    text_avail = torch.tensor(masks[split][condition]["text"], dtype=torch.float32)
    if len(image_avail) != n or len(text_avail) != n:
        raise ValueError(f"{split}/{condition}: mask length {len(image_avail)} != {n} rows")

    out = dict(base, image_avail=image_avail, text_avail=text_avail)
    if blank_inputs:
        if "image" in base:
            out["image"] = base["image"] * image_avail.unsqueeze(1)
        if "text" in base:
            out["text"] = torch.where(text_avail.bool().unsqueeze(1), base["text"], torch.full_like(base["text"], pad_id))
    return out


def condition_loaders(base: dict[str, torch.Tensor], masks: dict, split: str,
                      image_ids: Sequence[str] | None = None, conditions: Sequence[str] = CONDITIONS,
                      **kwargs) -> dict[str, DataLoader]:
    """One unshuffled loader per condition. Pass `image_ids` (the split's TSV order) to check row alignment."""
    return {c: make_loader(condition_tensors(base, masks, split, c, image_ids, **kwargs)) for c in conditions}


def evaluate_conditions(model: nn.Module, loaders: dict[str, DataLoader], task: str, device: torch.device):
    """Return ({condition: compute_metrics(...)}, {condition: (preds, probs)})."""
    metrics, outputs = {}, {}
    for condition, loader in loaders.items():
        preds, probs, _ = predict(model, loader, device)
        metrics[condition] = compute_metrics(loader.dataset.tensors["label"], preds, task)
        outputs[condition] = (preds, probs)
    return metrics, outputs


def mean_macro_f1(metrics: dict[str, dict], conditions: Sequence[str] = CONDITIONS) -> float:
    return float(np.mean([metrics[c]["macro_f1"] for c in conditions]))


def condition_selector(dev_loaders: dict[str, DataLoader], task: str, device: torch.device):
    """`select_fn` for train_model: score = mean validation macro-F1 over all conditions in `dev_loaders`.

    Each epoch's history entry also records the per-condition validation macro-F1 (`dev_macro_f1_<condition>`).
    """
    def select(model: nn.Module) -> tuple[float, dict]:
        metrics, _ = evaluate_conditions(model, dev_loaders, task, device)
        extra = {f"dev_macro_f1_{c}": m["macro_f1"] for c, m in metrics.items()}
        return mean_macro_f1(metrics, list(dev_loaders)), extra
    return select


def save_condition_predictions(df, outputs: dict, task: str, out_dir: Path, split: str) -> None:
    """predictions_<split>_<condition>.csv for each condition (same columns as the Part A/B prediction files)."""
    for condition, (preds, probs) in outputs.items():
        save_predictions(df, preds, probs, task, Path(out_dir) / f"predictions_{split}_{condition}.csv")


def run_record(masks_path: Path = MASKS_PATH) -> dict:
    """Fields to store in each Part C metrics.json so every run is tied to the exact masks it used."""
    return {"mask_file": Path(masks_path).relative_to(config.ROOT).as_posix(),
            "mask_sha256": mask_fingerprint(masks_path), "conditions": list(CONDITIONS)}
