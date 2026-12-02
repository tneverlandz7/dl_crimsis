"""Fixed missing-modality masks for Part C1 (Part A informativeness splits, dev and test).

Every model and seed is evaluated on the same masks, which are committed as masks/c1_masks.json:

    {"meta": {..., "image_id": {split: [row order]}},
     "dev":  {condition: {"image": [0/1 per row], "text": [0/1 per row]}},
     "test": {...}}

1 = modality available, 0 = missing. Conditions: complete, image25, image50, text25, text50.

Design:
- Stratified by label: each class loses the same share of rows, so a condition does not change the class balance.
  Per-class counts use largest-remainder rounding, so the overall missing count is exactly round(rate * N).
- Nested: within each class, rows are ranked once at random; the 25% set is the lowest-ranked quarter and the
  50% set the lowest-ranked half, so every row missing at 25% is also missing at 50%.
- Image and text rankings are drawn independently, from separate streams of one fixed seed.
- Only one modality is missing per condition, so no row ever loses both.

    python -m src.masks            # write masks/c1_masks.json
    python -m src.masks --check    # verify the committed file against the split TSVs and the generator

Reads the split TSVs only; it does not train or evaluate, so it adds no env_tracker.csv row.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data import load_split

TASK = "informative"
SPLITS = ("dev", "test")
MODALITIES = ("image", "text")
RATES = {"25": 0.25, "50": 0.50}
CONDITIONS = ("complete", "image25", "image50", "text25", "text50")
MASK_SEED = 2026
MASKS_PATH = config.ROOT / "masks" / "c1_masks.json"


def _allocate(class_sizes: np.ndarray, rate: float) -> np.ndarray:
    """Per-class missing counts proportional to class size, summing exactly to round(rate * N)."""
    exact = class_sizes * rate
    counts = np.floor(exact).astype(int)
    shortfall = int(round(rate * class_sizes.sum())) - counts.sum()
    order = np.argsort(-(exact - counts), kind="stable")  # largest remainder first, ties -> lower class index
    counts[order[:shortfall]] += 1
    return counts


def _missing_ranks(labels: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Random rank of each row within its class, and the per-class missing count for every rate."""
    classes = np.unique(labels)
    ranks = np.empty(len(labels), dtype=int)
    for c in classes:
        idx = np.flatnonzero(labels == c)
        ranks[idx] = rng.permutation(len(idx))
    sizes = np.array([(labels == c).sum() for c in classes])
    counts = {name: dict(zip(classes, _allocate(sizes, rate))) for name, rate in RATES.items()}
    return ranks, counts


def modality_masks(labels: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Availability mask (1 = available) for each missing rate, stratified by label and nested across rates."""
    ranks, counts = _missing_ranks(labels, rng)
    out = {}
    for name in RATES:
        k = np.array([counts[name][c] for c in labels])
        out[name] = (ranks >= k).astype(int)  # rows ranked below their class's missing count are missing
    return out


def generate_masks(seed: int = MASK_SEED, root: Path | None = None) -> dict:
    streams = np.random.SeedSequence(seed).spawn(len(SPLITS) * len(MODALITIES))
    masks = {"meta": {
        "task": TASK, "seed": seed, "conditions": list(CONDITIONS), "rates": RATES,
        "stratified_by": "label", "nested": True, "missing_value": 0,
        "description": "1 = available, 0 = missing; image and text masks drawn independently",
        "image_id": {},
    }}
    for s_i, split in enumerate(SPLITS):
        df = load_split(TASK, split, root)
        labels = df["label"].to_numpy()
        n = len(df)
        by_modality = {m: modality_masks(labels, np.random.default_rng(streams[s_i * len(MODALITIES) + m_i]))
                       for m_i, m in enumerate(MODALITIES)}
        ones = [1] * n
        split_masks = {"complete": {"image": ones, "text": ones}}
        for m in MODALITIES:
            other = "text" if m == "image" else "image"
            for name in RATES:
                split_masks[f"{m}{name}"] = {m: by_modality[m][name].tolist(), other: ones}
        masks[split] = split_masks
        masks["meta"]["image_id"][split] = df["image_id"].tolist()
    return masks


def verify_masks(masks: dict, root: Path | None = None) -> list[str]:
    """Check structure, row alignment with the TSVs, exact rates, stratification and nesting. Returns problems."""
    problems = []
    for split in SPLITS:
        df = load_split(TASK, split, root)
        n, labels = len(df), df["label"].to_numpy()
        if masks["meta"]["image_id"].get(split) != df["image_id"].tolist():
            problems.append(f"{split}: image_id order does not match the TSV")
        if set(masks[split]) != set(CONDITIONS):
            problems.append(f"{split}: conditions {sorted(masks[split])} != {sorted(CONDITIONS)}")
            continue
        for cond in CONDITIONS:
            for m in MODALITIES:
                v = np.asarray(masks[split][cond][m])
                if len(v) != n or not set(np.unique(v)) <= {0, 1}:
                    problems.append(f"{split}/{cond}/{m}: expected {n} values in {{0, 1}}")
                    continue
                missing_rate = RATES.get(cond.removeprefix(m), 0.0) if cond.startswith(m) else 0.0
                if (v == 0).sum() != round(missing_rate * n):
                    problems.append(f"{split}/{cond}/{m}: {(v == 0).sum()} missing, expected {round(missing_rate * n)}")
                for c in np.unique(labels):
                    share = (v[labels == c] == 0).mean()
                    if abs(share - missing_rate) > 1 / (labels == c).sum() + 1e-9:
                        problems.append(f"{split}/{cond}/{m}: class {c} missing share {share:.4f} != {missing_rate}")
            both = (np.asarray(masks[split][cond]["image"]) == 0) & (np.asarray(masks[split][cond]["text"]) == 0)
            if both.any():
                problems.append(f"{split}/{cond}: {both.sum()} rows miss both modalities")
        for m in MODALITIES:
            low, high = np.asarray(masks[split][f"{m}25"][m]), np.asarray(masks[split][f"{m}50"][m])
            if ((low == 0) & (high == 1)).any():
                problems.append(f"{split}/{m}: 25% missing set is not a subset of the 50% set")
    return problems


def save_masks(masks: dict, path: Path = MASKS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # One mask per line keeps the file readable and the diffs small.
    lines = ["{", f'  "meta": {json.dumps(masks["meta"])},']
    for s_i, split in enumerate(SPLITS):
        lines.append(f'  "{split}": {{')
        for c_i, cond in enumerate(CONDITIONS):
            end = "," if c_i < len(CONDITIONS) - 1 else ""
            lines.append(f'    "{cond}": {json.dumps(masks[split][cond], separators=(",", ":"))}{end}')
        lines.append("  }" + ("," if s_i < len(SPLITS) - 1 else ""))
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_masks(path: Path = MASKS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mask_fingerprint(path: Path = MASKS_PATH) -> str:
    """SHA-256 of the mask file's content (line endings normalised); record it with every Part C run."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def summarise(masks: dict) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        for cond in CONDITIONS:
            image, text = (np.asarray(masks[split][cond][m]) for m in MODALITIES)
            rows.append({"split": split, "condition": cond, "rows": len(image),
                         "image_missing": int((image == 0).sum()), "text_missing": int((text == 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=MASKS_PATH)
    p.add_argument("--seed", type=int, default=MASK_SEED)
    p.add_argument("--check", action="store_true", help="Verify the existing file instead of writing it")
    args = p.parse_args()

    if args.check:
        masks = load_masks(args.out)
        problems = verify_masks(masks)
        regenerated = generate_masks(masks["meta"]["seed"])
        if any(masks[s] != regenerated[s] for s in SPLITS):
            problems.append("file differs from the generator output for its recorded seed")
        print(summarise(masks).to_string(index=False))
        print(f"sha256 {mask_fingerprint(args.out)}")
        print("OK" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit(1 if problems else 0)

    masks = generate_masks(args.seed)
    problems = verify_masks(masks)
    if problems:
        raise SystemExit("Generated masks failed verification:\n  " + "\n  ".join(problems))
    save_masks(masks, args.out)
    print(summarise(masks).to_string(index=False))
    print(f"-> {args.out}  sha256 {mask_fingerprint(args.out)}")


if __name__ == "__main__":
    main()
