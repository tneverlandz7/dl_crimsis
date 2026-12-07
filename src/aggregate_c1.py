"""Aggregate Part C1 runs: macro-F1 per missing-modality condition, mean ± std over seeds, and one figure.

Reads results/C/informative/<model>/seed<k>/metrics.json. Each file must contain "dev" and "test" blocks
of the form {condition: compute_metrics(...)} plus "mask_sha256" (see src.missing.run_record).
Read-only: it adds no env_tracker.csv row.

    python -m src.aggregate_c1

Writes results/C/informative/summary.csv (one row per model), runs.csv (one row per run),
figures/C_informative_macro_f1_by_condition.png and per-condition confusion matrices.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.masks import CONDITIONS, MASKS_PATH, mask_fingerprint  # noqa: E402
from src.metrics import plot_confusion_matrix  # noqa: E402

RESULTS = config.RESULTS_DIR / "C" / "informative"
FIGURE = config.FIGURES_DIR / "C_informative_macro_f1_by_condition.png"

# Fixed colours and distinct markers keep model identities consistent across plots.
STYLE_ORDER = ["fusion", "fusion_moddrop", "fusion_moddrop_noind"]
DISPLAY_NAMES = {
    "fusion": "Simple fusion",
    "fusion_moddrop": "Modality dropout",
    "fusion_moddrop_noind": "Dropout without indicators",
}
COLOURS = ["#257de0", "#b84816", "#007f6b"]
MARKERS = ["o", "s", "^"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load_runs(results_dir: Path) -> dict[str, list[dict]]:
    runs = {}
    for model_dir in sorted(d for d in results_dir.iterdir() if d.is_dir()):
        files = sorted(model_dir.glob("seed*/metrics.json"))
        model_runs = [json.loads(f.read_text()) for f in files]
        model_runs = [r for r in model_runs if isinstance(r.get("test"), dict) and "complete" in r["test"]]
        if model_runs:
            runs[model_dir.name] = model_runs
    return runs


def check_masks(runs: dict[str, list[dict]], masks_path: Path) -> list[str]:
    """Every run must have used the committed mask file (identical masks across models and seeds)."""
    expected = mask_fingerprint(masks_path)
    return [f"{r.get('experiment_id', model)}: mask_sha256 {r.get('mask_sha256')!r} != committed {expected[:12]}…"
            for model, model_runs in runs.items() for r in model_runs if r.get("mask_sha256") != expected]


def check_runs(runs: dict[str, list[dict]]) -> list[str]:
    """Reject partial seed comparisons and incomplete condition blocks before writing a summary."""
    problems = []
    for model, model_runs in runs.items():
        seeds = [r.get("seed") for r in model_runs]
        if len(seeds) != len(config.SEEDS) or set(seeds) != set(config.SEEDS):
            problems.append(f"{model}: expected seeds {list(config.SEEDS)} once each, got {seeds}")
        for run in model_runs:
            name = run.get("experiment_id", model)
            for split in ("dev", "test"):
                block = run.get(split, {})
                if not isinstance(block, dict) or set(block) != set(CONDITIONS):
                    problems.append(f"{name}: {split} must contain all five conditions")
    return problems


def median_run(runs: list[dict]) -> dict:
    """Choose one seed by median five-condition validation score, never by test performance."""
    scores = sorted(r["val_macro_f1"] for r in runs)
    median = scores[(len(scores) - 1) // 2]
    return min((r for r in runs if r["val_macro_f1"] == median), key=lambda r: r["seed"])


def save_confusion_matrices(runs: dict[str, list[dict]], figures_dir: Path) -> None:
    """Use the same validation-selected seed for all five test conditions of each model."""
    for model, model_runs in runs.items():
        chosen = median_run(model_runs)
        for condition in CONDITIONS:
            path = figures_dir / f"C_informative_{model}_{condition}_cm_test_median.png"
            plot_confusion_matrix(
                chosen["test"][condition], path,
                title=f"{model} - {condition}\nseed {chosen['seed']}, median validation mean",
            )


def run_row(model: str, run: dict) -> dict:
    row = {"model": model, "seed": run.get("seed"), "experiment_id": run.get("experiment_id"),
           "val_selection_score": run.get("val_macro_f1"), "selected_epoch": run.get("selected_epoch"),
           "trainable_params": run.get("trainable_params"), "train_time_s": run.get("train_time_s")}
    for split in ("dev", "test"):
        for c in CONDITIONS:
            row[f"{split}_macro_f1_{c}"] = run[split][c]["macro_f1"]
        row[f"{split}_macro_f1_mean_conditions"] = float(np.mean([run[split][c]["macro_f1"] for c in CONDITIONS]))
    for c in CONDITIONS:
        row[f"test_accuracy_{c}"] = run["test"][c]["accuracy"]
        row[f"test_drop_{c}"] = run["test"]["complete"]["macro_f1"] - run["test"][c]["macro_f1"]
    return row


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    numeric = [c for c in rows.columns if c not in ("model", "seed", "experiment_id")]
    for model, group in rows.groupby("model", sort=False):
        entry = {"model": model, "n_seeds": len(group)}
        for col in numeric:
            values = group[col].astype(float)
            entry[f"{col}_mean"] = values.mean()
            entry[f"{col}_std"] = values.std(ddof=1) if len(values) > 1 else 0.0
        out.append(entry)
    return pd.DataFrame(out)


def styles(models: list[str]) -> dict[str, tuple[str, str]]:
    """Known model names keep their fixed slot; other names take the free slots in alphabetical order."""
    if len(models) > len(COLOURS):
        raise ValueError(f"{len(models)} models {models}; at most {len(COLOURS)} - facet or fold instead of adding hues")
    slots = {m: STYLE_ORDER.index(m) for m in models if m in STYLE_ORDER}
    free = [i for i in range(len(COLOURS)) if i not in slots.values()]
    for m in sorted(m for m in models if m not in slots):
        slots[m] = free.pop(0)
    return {m: (COLOURS[i], MARKERS[i]) for m, i in slots.items()}


def plot(summary: pd.DataFrame, path: Path) -> None:
    """Two panels sharing one y-axis: test macro-F1 as images (left) or text (right) go missing."""
    models = summary["model"].tolist()
    model_style = styles(models)
    rates = [0, 25, 50]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    lows, highs = [], []
    for ax, modality, title in zip(axes, ("image", "text"), ("Images missing", "Text missing")):
        conditions = ["complete", f"{modality}25", f"{modality}50"]
        for i, (_, r) in enumerate(summary.iterrows()):
            colour, marker = model_style[r["model"]]
            x = np.array(rates) + 1.2 * (i - (len(models) - 1) / 2)  # dodge so error bars do not overlap
            mean = np.array([r[f"test_macro_f1_{c}_mean"] for c in conditions])
            std = np.array([r[f"test_macro_f1_{c}_std"] for c in conditions])
            lows.append((mean - std).min())
            highs.append((mean + std).max())
            ax.errorbar(x, mean, yerr=std, color=colour, marker=marker, markersize=8, linewidth=2,
                        capsize=3, elinewidth=1, markeredgecolor="white", markeredgewidth=1.5,
                        label=f"{DISPLAY_NAMES.get(r['model'], r['model'])} (n={int(r['n_seeds'])})")
        ax.set_title(title, fontsize=11, color=TEXT, loc="left")
        ax.set_xticks(rates, [f"{x}%" for x in rates])
        ax.set_xlim(-6, 56)
        ax.set_xlabel("Share of test examples with the modality missing", fontsize=9, color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)
    pad = 0.02
    axes[0].set_ylim(min(lows) - pad, max(highs) + pad)
    axes[0].set_ylabel("Test macro-F1 (mean ± std over seeds)", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False, fontsize=9)
    fig.suptitle("Part C1: robustness of fusion to missing modalities (informative task)",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    p.add_argument("--figure", type=Path, default=FIGURE)
    p.add_argument("--cm-dir", type=Path, default=config.FIGURES_DIR)
    p.add_argument("--masks", type=Path, default=MASKS_PATH)
    args = p.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"No Part C runs with per-condition test metrics under {args.results_dir}")
    problems = check_masks(runs, args.masks) + check_runs(runs)
    if problems:
        raise SystemExit("Invalid Part C1 comparison:\n  " + "\n  ".join(problems))

    rows = pd.DataFrame([run_row(model, r) for model, model_runs in runs.items() for r in model_runs])
    summary = summarise(rows)
    chosen = {model: median_run(model_runs) for model, model_runs in runs.items()}
    summary["cm_seed"] = summary["model"].map(lambda m: chosen[m]["seed"])
    summary["cm_selected_epoch"] = summary["model"].map(lambda m: chosen[m]["selected_epoch"])
    rows.to_csv(args.results_dir / "runs.csv", index=False)
    summary.to_csv(args.results_dir / "summary.csv", index=False)
    plot(summary, args.figure)
    save_confusion_matrices(runs, args.cm_dir)

    print("Part C1 - test macro-F1 per condition (mean +/- sample std over seeds)")
    header = "  ".join(f"{c:>15s}" for c in [*CONDITIONS, "mean"])
    print(f"  {'model':22s} n  {header}  val_select")
    for _, r in summary.iterrows():
        cells = [f"{r[f'test_macro_f1_{c}_mean']:.4f}+/-{r[f'test_macro_f1_{c}_std']:.4f}" for c in CONDITIONS]
        cells.append(f"{r['test_macro_f1_mean_conditions_mean']:.4f}+/-{r['test_macro_f1_mean_conditions_std']:.4f}")
        print(f"  {r['model']:22s} {int(r['n_seeds'])}  " + "  ".join(f"{c:>15s}" for c in cells)
              + f"  {r['val_selection_score_mean']:.4f}")
    print(f"-> {args.results_dir / 'summary.csv'}, {args.results_dir / 'runs.csv'}, {args.figure}")


if __name__ == "__main__":
    main()
