"""Checks for the Part C1 masks and evaluation harness. Synthetic tensors and toy models only.

    python -m tests.test_c1_harness

Reads the split TSVs and masks/c1_masks.json, trains nothing real and writes no env_tracker.csv row
(aggregation output goes to a temporary folder).
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import aggregate_c1
from src.data import load_split
from src.masks import CONDITIONS, MASKS_PATH, generate_masks, load_masks, mask_fingerprint, verify_masks
from src.metrics import compute_metrics
from src.missing import (condition_loaders, condition_selector, condition_tensors, evaluate_conditions,
                         mean_macro_f1, run_record)
from src.train import make_loader, train_model
from src.utils import set_seed

DEVICE = torch.device("cpu")
TASK = "informative"


class ToyFusion(nn.Module):
    """Tiny model that, like the C1 models, zeroes a missing modality's representation."""

    def __init__(self):
        super().__init__()
        self.image = nn.Linear(8, 4)
        self.text = nn.Embedding(20, 4, padding_idx=0)
        self.out = nn.Linear(4 + 4 + 2, 2)

    def forward(self, batch):
        image = self.image(batch["image"]) * batch["image_avail"].unsqueeze(1)
        text = self.text(batch["text"]).mean(1) * batch["text_avail"].unsqueeze(1)
        return self.out(torch.cat([image, text, batch["image_avail"][:, None], batch["text_avail"][:, None]], 1))


def synthetic_split(n: int, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    label = torch.randint(0, 2, (n,), generator=g)
    image = torch.randn(n, 8, generator=g) + label[:, None].float()
    text = torch.randint(1, 20, (n, 12), generator=g)
    return {"image": image, "text": text, "label": label}


def test_masks():
    masks = load_masks()
    assert verify_masks(masks) == [], verify_masks(masks)
    regenerated = generate_masks(masks["meta"]["seed"])
    assert all(masks[s] == regenerated[s] for s in ("dev", "test")), "committed masks differ from the generator"
    assert generate_masks(masks["meta"]["seed"] + 1)["dev"] != masks["dev"], "seed has no effect"

    dev = masks["dev"]
    for m in ("image", "text"):
        low, high = np.array(dev[f"{m}25"][m]), np.array(dev[f"{m}50"][m])
        assert ((low == 0) <= (high == 0)).all(), "25% set must be inside the 50% set"
    image_missing = np.array(dev["image50"]["image"]) == 0
    text_missing = np.array(dev["text50"]["text"]) == 0
    overlap = (image_missing & text_missing).mean()
    assert 0.15 < overlap < 0.35, f"image/text masks look dependent (overlap {overlap:.3f}, expected ~0.25)"

    tampered = json.loads(json.dumps(masks))
    tampered["dev"]["image25"]["image"][0] ^= 1
    assert verify_masks(tampered), "a flipped mask entry was not detected"
    tampered = json.loads(json.dumps(masks))
    tampered["meta"]["image_id"]["test"] = list(reversed(tampered["meta"]["image_id"]["test"]))
    assert any("order" in p for p in verify_masks(tampered)), "a row-order mismatch was not detected"


def test_condition_tensors():
    masks = load_masks()
    df = load_split(TASK, "dev")
    base = synthetic_split(len(df), 0)
    image_before, text_before = base["image"].clone(), base["text"].clone()

    complete = condition_tensors(base, masks, "dev", "complete", df["image_id"])
    assert torch.equal(complete["image"], base["image"]) and torch.equal(complete["text"], base["text"])
    assert complete["image_avail"].dtype == torch.float32 and complete["image_avail"].sum() == len(df)

    img50 = condition_tensors(base, masks, "dev", "image50", df["image_id"])
    missing = img50["image_avail"] == 0
    assert missing.sum() == round(0.5 * len(df))
    assert img50["image"][missing].abs().sum() == 0 and torch.equal(img50["image"][~missing], base["image"][~missing])
    assert torch.equal(img50["text"], base["text"]) and img50["text_avail"].sum() == len(df)

    txt25 = condition_tensors(base, masks, "dev", "text25", df["image_id"], pad_id=0)
    missing = txt25["text_avail"] == 0
    assert (txt25["text"][missing] == 0).all() and torch.equal(txt25["text"][~missing], base["text"][~missing])

    kept = condition_tensors(base, masks, "dev", "image50", blank_inputs=False)
    assert torch.equal(kept["image"], base["image"]), "blank_inputs=False must leave inputs untouched"
    assert torch.equal(base["image"], image_before) and torch.equal(base["text"], text_before), "base was mutated"

    for bad_ids in (list(reversed(df["image_id"])), list(df["image_id"])[:-1]):
        try:
            condition_tensors(base, masks, "dev", "image25", bad_ids)
        except ValueError:
            pass
        else:
            raise AssertionError("misaligned rows were accepted")


def test_evaluate_and_select():
    masks = load_masks()
    df = load_split(TASK, "dev")
    set_seed(0)
    dev_loaders = condition_loaders(synthetic_split(len(df), 1), masks, "dev", df["image_id"])
    train_loader = make_loader(dict(synthetic_split(512, 2), image_avail=torch.ones(512), text_avail=torch.ones(512)),
                               shuffle=True, seed=0)

    model = ToyFusion()
    metrics, outputs = evaluate_conditions(model, dev_loaders, TASK, DEVICE)
    assert list(metrics) == list(CONDITIONS) and list(outputs) == list(CONDITIONS)
    preds, probs = outputs["image50"]
    assert preds.shape == (len(df),) and probs.shape == (len(df), 2)
    score, extra = condition_selector(dev_loaders, TASK, DEVICE)(model)
    assert abs(score - mean_macro_f1(metrics)) < 1e-12
    assert set(extra) == {f"dev_macro_f1_{c}" for c in CONDITIONS}

    set_seed(0)
    result = train_model(ToyFusion(), train_loader, dev_loaders["complete"], TASK, DEVICE, max_epochs=5,
                         select_fn=condition_selector(dev_loaders, TASK, DEVICE))
    first = result.history[0]
    assert {"selection_score", "dev_macro_f1", *extra} <= set(first)
    best = max(h["selection_score"] for h in result.history)
    assert result.best_val_macro_f1 == best
    assert result.history[result.selected_epoch - 1]["selection_score"] == best

    # The selection score, not the complete-condition F1, decides the epoch and early stopping.
    calls = iter(range(1, 100))
    decreasing = lambda m: (1.0 / next(calls), {})  # noqa: E731  (best at epoch 1)
    set_seed(0)
    result = train_model(ToyFusion(), train_loader, dev_loaders["complete"], TASK, DEVICE, select_fn=decreasing)
    assert result.selected_epoch == 1 and result.epochs_run == 4 and result.early_stopped

    set_seed(0)
    plain = train_model(ToyFusion(), train_loader, dev_loaders["complete"], TASK, DEVICE, max_epochs=2)
    assert "selection_score" not in plain.history[0], "default behaviour must not change"


def fake_run(model: str, seed: int, quality: float, sha: str) -> dict:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 400)
    blocks = {}
    for split in ("dev", "test"):
        blocks[split] = {}
        for i, c in enumerate(CONDITIONS):
            keep = rng.random(400) < quality - 0.04 * (i % 3)
            blocks[split][c] = compute_metrics(y, np.where(keep, y, 1 - y), TASK)
    return {"model": model, "seed": seed, "experiment_id": f"C-inf-{model}-s{seed}-final-01",
            "val_macro_f1": mean_macro_f1(blocks["dev"]), "selected_epoch": 3, "trainable_params": 1000,
            "train_time_s": 1.0, "mask_sha256": sha, **blocks}


def test_aggregate():
    sha = run_record()["mask_sha256"]
    assert sha == mask_fingerprint(MASKS_PATH) and len(sha) == 64
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp) / "C" / "informative"
        for model, quality in (("fusion", 0.85), ("fusion_moddrop", 0.88), ("my_custom_name", 0.8)):
            for seed in (0, 1, 2):
                out = results / model / f"seed{seed}"
                out.mkdir(parents=True)
                (out / "metrics.json").write_text(json.dumps(fake_run(model, seed, quality, sha)))
        runs = aggregate_c1.load_runs(results)
        assert aggregate_c1.check_masks(runs, MASKS_PATH) == []
        assert aggregate_c1.check_runs(runs) == []
        partial = dict(runs, fusion=runs["fusion"][:2])
        assert aggregate_c1.check_runs(partial), "an incomplete seed comparison was accepted"
        duplicate = dict(runs, fusion=[runs["fusion"][0]] * 3)
        assert aggregate_c1.check_runs(duplicate), "duplicate seeds were accepted"
        broken = json.loads(json.dumps(runs))
        del broken["fusion"][0]["dev"]["text50"]
        assert aggregate_c1.check_runs(broken), "an incomplete condition block was accepted"
        rows = [aggregate_c1.run_row(m, r) for m, rs in runs.items() for r in rs]
        import pandas as pd
        summary = aggregate_c1.summarise(pd.DataFrame(rows))
        assert len(summary) == 3 and (summary["n_seeds"] == 3).all()
        assert {"test_macro_f1_image50_mean", "test_drop_text50_std", "test_macro_f1_mean_conditions_mean"} <= set(summary)
        styles = aggregate_c1.styles(summary["model"].tolist())
        assert styles["fusion"][0] == aggregate_c1.COLOURS[0] and len({s[0] for s in styles.values()}) == 3
        figure = Path(tmp) / "fig.png"
        aggregate_c1.plot(summary, figure)
        assert figure.stat().st_size > 10_000
        matrices = Path(tmp) / "matrices"
        aggregate_c1.save_confusion_matrices(runs, matrices)
        assert len(list(matrices.glob("*_cm_test_median.png"))) == 15

        stale = results / "fusion" / "seed0" / "metrics.json"
        stale.write_text(json.dumps(fake_run("fusion", 0, 0.85, "0" * 64)))
        assert len(aggregate_c1.check_masks(aggregate_c1.load_runs(results), MASKS_PATH)) == 1


def test_median_selection():
    # Test scores must not influence which seed supplies any confusion matrix.
    runs = [{"seed": 0, "val_macro_f1": 0.7, "test": {"complete": {"macro_f1": 1.0}}},
            {"seed": 1, "val_macro_f1": 0.9, "test": {"complete": {"macro_f1": 0.0}}},
            {"seed": 2, "val_macro_f1": 0.8, "test": {"complete": {"macro_f1": 0.5}}}]
    assert aggregate_c1.median_run(runs)["seed"] == 2
    runs[0]["val_macro_f1"] = 0.8
    assert aggregate_c1.median_run(runs)["seed"] == 0, "validation tie must choose the lowest seed"


if __name__ == "__main__":
    for test in (test_masks, test_condition_tensors, test_evaluate_and_select, test_aggregate, test_median_selection):
        test()
        print(f"PASS {test.__name__}")
