"""Environmental impact summary for the report, built from env_tracker.csv.

    python -m src.env_report
    python -m src.env_report --ci-range 150 300   # optional carbon-intensity sensitivity (gCO2e/kWh)

Writes results/env/ (stage_summary.csv, model_summary.csv, scaling.csv, runs.csv, summary.json)
and figures/env_*.png. Reads only logged data, so it adds no tracker rows. Re-run after new runs.
"""

import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.env_logger import meta_path_for  # noqa: E402

OUT_DIR = config.RESULTS_DIR / "env"
STAGES = ["Development", "Final training", "Evaluation", "Part C extension", "Artefact production"]
BASELINES = {"A": "majority", "B": "image_only"}  # reference model for marginal carbon cost
SCALES = (1, 10, 100)

VIOLET, PEACH, LIGHT, DARKER, GRAY, COBALT, CYAN, MAUVE = (
    "#403BE3", "#D292FF", "#CBCBF3", "#B6B2EF", "#9B9B9B", "#3341A4", "#2B9CE8", "#C16DA9")
PART_COLORS = {"A": VIOLET, "B": PEACH, "C": CYAN, "shared": GRAY}


def short_device(device: str) -> str:
    gpu = re.search(r"GeForce (RTX \d+)( Laptop)?", device)
    if gpu:
        return f"{gpu.group(1)}{' Laptop' if gpu.group(2) else ''} GPU"
    if "Apple" in device:
        return re.search(r"(Apple M\d[\w ]*?) x", device).group(1) + " CPU"
    if "AuthenticAMD" in device:
        return "AMD CPU"
    if "GenuineIntel" in device:
        return "Intel CPU"
    return device.split("|")[0].strip()


def stage(row) -> str:
    if row.part == "C":
        return "Part C extension"
    if row.part == "shared":
        return "Artefact production"
    return "Final training" if row.run_type == "final" else "Development"


def energy_method(row, meta: dict) -> str:
    """Logged method if available; older rows are inferred by checking them against the fallback formula."""
    if row.experiment_id in meta:
        return meta[row.experiment_id]["method"]
    ram = re.search(r"(\d+) GB RAM", row.device)
    watts = config.CPU_POWER_W * config.CPU_UTIL + config.RAM_POWER_W_PER_GB * (float(ram.group(1)) if ram else 0)
    implied_runtime = row.energy_kwh * 3.6e6 / (watts * config.PUE)
    if abs(implied_runtime - row.runtime_s) <= 0.051 + 0.01 * row.runtime_s:
        return "estimate (inferred)"
    return "codecarbon (inferred)"


def load_runs(outlier_w: float) -> pd.DataFrame:
    df = pd.read_csv(config.ENV_TRACKER, dtype={"experiment_id": str, "seed": str})
    meta_file = meta_path_for(config.ENV_TRACKER)
    meta = {}
    if meta_file.exists():
        for line in meta_file.read_text().splitlines():
            if line.strip():
                m = json.loads(line)
                meta[m["experiment_id"]] = m
    df["stage"] = df.apply(stage, axis=1)
    df["hardware"] = df.device.map(short_device)
    df["method"] = df.apply(energy_method, axis=1, meta=meta)
    # CodeCarbon's own measured duration where logged, since its window is longer than our runtime
    duration = df.experiment_id.map(lambda i: meta.get(i, {}).get("tracker_duration_s")).astype(float)
    df["implied_power_w"] = df.energy_kwh * 3.6e6 / duration.fillna(df.runtime_s).clip(lower=0.1)
    df["outlier"] = df.implied_power_w > outlier_w

    # sensitivity only: outliers replaced by the median power of the same model on the same hardware
    ok = df[~df.outlier]
    typical = ok.groupby(["model", "hardware"]).implied_power_w.median()
    fallback = ok.groupby("hardware").implied_power_w.median()

    def adjusted(row):
        if not row.outlier:
            return row.energy_kwh
        power = typical.get((row.model, row.hardware), fallback.get(row.hardware, np.nan))
        return row.runtime_s * power / 3.6e6

    df["energy_kwh_adjusted"] = df.apply(adjusted, axis=1)
    return df


def stage_table(df: pd.DataFrame) -> pd.DataFrame:
    total = df.energy_kwh.sum()
    rows = []
    for s in STAGES:
        g = df[df.stage == s]
        if s == "Development":
            note = ", ".join(f"{n} {t}" for t, n in g.run_type.value_counts().items())
        elif s == "Evaluation":
            note = "included in final training rows (each run trains and evaluates in one process)"
        elif s == "Artefact production":
            note = "ResNet18 feature cache" if len(g) else ""
        else:
            note = f"{g.model.nunique()} models" if len(g) else "not started"
        rows.append({"stage": s, "runs": len(g), "runtime_s": g.runtime_s.sum(), "energy_kwh": g.energy_kwh.sum(),
                     "emissions_kgco2e": g.emissions_kgco2e.sum(),
                     "share": g.energy_kwh.sum() / total if total else 0, "notes": note})
    rows.append({"stage": "Total", "runs": len(df), "runtime_s": df.runtime_s.sum(), "energy_kwh": total,
                 "emissions_kgco2e": df.emissions_kgco2e.sum(), "share": 1.0, "notes": ""})
    return pd.DataFrame(rows)


def load_f1() -> dict:
    """{(part, task, model): test macro-F1 mean} from every aggregated summary.csv."""
    f1 = {}
    for path in config.RESULTS_DIR.glob("*/*/summary.csv"):
        part, task = path.parent.parent.name, path.parent.name
        s = pd.read_csv(path)
        if "test_macro_f1_mean" in s:
            for _, r in s.iterrows():
                f1[(part, task, r.model)] = r.test_macro_f1_mean
    return f1


def model_table(df: pd.DataFrame) -> pd.DataFrame:
    f1 = load_f1()
    final = df[(df.run_type == "final") & df.part.isin(["A", "B", "C"])]
    rows = []
    for (part, task, model), g in final.groupby(["part", "task", "model"]):
        e, c = g.energy_kwh.mean(), g.emissions_kgco2e.mean()
        score = f1.get((part, task, model), np.nan)
        rows.append({"part": part, "task": task, "model": model, "seeds": len(g),
                     "hardware": ", ".join(sorted(g.hardware.unique())), "outlier_runs": int(g.outlier.sum()),
                     "test_macro_f1": score, "energy_kwh_per_run": e,
                     "energy_kwh_per_run_adjusted": g.energy_kwh_adjusted.mean(), "emissions_kgco2e_per_run": c,
                     "energy_kwh_total": g.energy_kwh.sum(), "emissions_kgco2e_total": g.emissions_kgco2e.sum(),
                     "f1_per_kwh": score / e, "f1_per_kgco2e": score / c})
    t = pd.DataFrame(rows)

    t["marginal_gco2e_per_f1_point"] = np.nan
    t["interpretation"] = ""
    for (part, task), g in t.groupby(["part", "task"]):
        base = g[g.model == BASELINES.get(part, "")]
        for i, r in g.iterrows():
            notes = []
            if len(base) and r.model != base.iloc[0].model:
                gain = (r.test_macro_f1 - base.iloc[0].test_macro_f1) * 100
                if gain >= 0.5:  # smaller gains make the ratio meaningless
                    t.loc[i, "marginal_gco2e_per_f1_point"] = (
                        (r.emissions_kgco2e_per_run - base.iloc[0].emissions_kgco2e_per_run) * 1000 / gain)
            # dominated = another model in the same task is no more expensive and no worse, and better in one
            better = g[(g.energy_kwh_per_run <= r.energy_kwh_per_run) & (g.test_macro_f1 >= r.test_macro_f1)
                       & ((g.energy_kwh_per_run < r.energy_kwh_per_run) | (g.test_macro_f1 > r.test_macro_f1))]
            if len(better):
                b = better.sort_values("test_macro_f1", ascending=False).iloc[0]
                notes.append(f"environmentally dominated by {b.model}"
                             + (" (different hardware)" if b.hardware != r.hardware else ""))
            else:
                notes.append("not dominated")
            if r.outlier_runs:
                notes.append(f"{r.outlier_runs} outlier run(s) in energy")
            t.loc[i, "interpretation"] = "; ".join(notes)
    return t


def scaling_table(df: pd.DataFrame, fixed_per_run: float, epoch_ratio: float, run_ratio: float) -> pd.DataFrame:
    train = df[df.part.isin(["A", "B", "C"])]
    features = df[df.part == "shared"].energy_kwh.sum()
    runs = len(train)
    fixed = fixed_per_run * runs
    data = train.energy_kwh.sum() - fixed
    rows = []
    for s in SCALES:
        r = run_ratio if s > 1 else 1
        h = epoch_ratio if s > 1 else 1
        f = fixed * r
        d = data * s * h * r + features * s
        rows.append({"scenario": {1: "Measured", 10: "Medium scale", 100: "Large scale"}[s], "dataset": f"{s}x",
                     "runs": round(runs * r), "fixed_kwh": f, "data_dependent_kwh": d, "energy_kwh": f + d,
                     "emissions_kgco2e": (f + d) * config.CARBON_INTENSITY_G_PER_KWH / 1000,
                     "assumptions": ("actual logged runs" if s == 1 else
                                     f"training and feature extraction x{s}; epochs x{h:g}; runs x{r:g}; "
                                     f"fixed {fixed_per_run:.2e} kWh per run not scaled")})
    return pd.DataFrame(rows)


def style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color="#111111", pad=12)
    ax.set_xlabel(xlabel, color="#333333")
    ax.set_ylabel(ylabel, color="#333333")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors="#333333")
    ax.grid(axis="x" if ax.get_xlabel() else "y", color="#E5E4F4", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str, rect=(0, 0, 1, 1)) -> None:
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(config.FIGURES_DIR / name, dpi=200, facecolor="white")
    plt.close(fig)


def plot_stages(stages: pd.DataFrame) -> None:
    s = stages[(stages.stage != "Total")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(s.stage, s.energy_kwh * 1000, color=[LIGHT if e == 0 else VIOLET for e in s.energy_kwh], height=0.6)
    for y, (e, share, n) in enumerate(zip(s.energy_kwh * 1000, s.share, s.runs)):
        label = f"{e:.2f} Wh  ({share:.0%}, {n} runs)" if n else "no separate runs"
        ax.text(e, y, "  " + label, va="center", fontsize=9, color="#333333")
    ax.set_xlim(0, s.energy_kwh.max() * 1000 * 1.45)
    style(ax, "Energy by workflow stage", "Energy (Wh)")
    save(fig, "env_energy_by_stage.png")


def plot_models(models: pd.DataFrame) -> None:
    t = models.sort_values(["part", "energy_kwh_total"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.5))
    labels = [f"{r.part}: {r.model}" for r in t.itertuples()]
    ax.barh(labels, t.energy_kwh_total * 1000, color=[PART_COLORS[p] for p in t.part], height=0.65)
    for y, (e, hw, n) in enumerate(zip(t.energy_kwh_total * 1000, t.hardware, t.outlier_runs)):
        flag = f" · {n} outlier run{'s' if n > 1 else ''}" if n else ""
        ax.text(e, y, f"  {e:.2f} Wh · {hw}{flag}", va="center", fontsize=8,
                color=MAUVE if n else "#333333")
    ax.set_xlim(0, t.energy_kwh_total.max() * 1000 * 1.9)
    ax.invert_yaxis()
    style(ax, "Final-run energy by model (all seeds)", "Energy (Wh)")
    save(fig, "env_energy_by_model.png")


def place_labels(ax, points, labels) -> None:
    """Put each label at the first offset that does not overlap a marker or an earlier label."""
    renderer = ax.figure.canvas.get_renderer()
    taken = []
    for x, y in points:
        px, py = ax.transData.transform((x, y))
        taken.append(matplotlib.transforms.Bbox([[px - 8, py - 8], [px + 8, py + 8]]))
    offsets = [(7, 5, "left"), (7, -13, "left"), (-7, 5, "right"), (-7, -13, "right"), (0, 11, "center"),
               (0, -20, "center")]
    for (x, y), text in zip(points, labels):
        for dx, dy, ha in offsets:
            a = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8,
                            color="#333333")
            box = a.get_window_extent(renderer)
            if not any(box.overlaps(b) for b in taken):
                break
            a.remove()
        else:
            a = ax.annotate(text, (x, y), textcoords="offset points", xytext=(7, 5), fontsize=8, color="#333333")
        taken.append(a.get_window_extent(renderer))


def plot_f1_vs_energy(models: pd.DataFrame) -> None:
    parts = [p for p in ("A", "B", "C") if (models.part == p).any() and models[models.part == p].test_macro_f1.notna().any()]
    fig, axes = plt.subplots(1, len(parts), figsize=(6.2 * len(parts), 4.6), squeeze=False)
    markers = {hw: m for hw, m in zip(sorted(models.hardware.unique()), "osD^vP")}
    tables = {}
    for ax, part in zip(axes[0], parts):
        t = models[(models.part == part) & models.test_macro_f1.notna()]
        tables[part] = t
        for r in t.itertuples():
            ax.scatter(r.energy_kwh_per_run * 1000, r.test_macro_f1, s=70, marker=markers[r.hardware],
                       color=PART_COLORS[part], edgecolor=COBALT, linewidth=0.8, zorder=3)
        ax.set_xscale("log")
        ax.margins(x=0.15, y=0.08)
        style(ax, f"Part {part}: macro-F1 vs energy per run", "Energy per run (Wh, log scale)", "Test macro-F1")
        ax.grid(axis="both", color="#E5E4F4", linewidth=0.8)
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=GRAY, label=hw) for hw, m in markers.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.canvas.draw()  # labels are placed in screen space, so the layout must be final first
    for ax, part in zip(axes[0], parts):
        t = tables[part]
        place_labels(ax, list(zip(t.energy_kwh_per_run * 1000, t.test_macro_f1)), list(t.model))
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "env_f1_vs_energy.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_scaling(scaling: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(scaling))
    ax.bar(x, scaling.data_dependent_kwh * 1000, color=VIOLET, width=0.55, label="Data-dependent")
    ax.bar(x, scaling.fixed_kwh * 1000, bottom=scaling.data_dependent_kwh * 1000, color=PEACH, width=0.55,
           label=f"Fixed ({scaling.fixed_kwh.iloc[0] * 1000:.2f} Wh, not scaled)")
    for i, r in scaling.iterrows():
        ax.text(i, r.energy_kwh * 1000 * 1.15, f"{r.energy_kwh * 1000:.1f} Wh\n{r.emissions_kgco2e * 1000:.1f} gCO₂e",
                ha="center", fontsize=9, color="#333333")
    ax.set_yscale("log")
    ax.set_ylim(top=scaling.energy_kwh.max() * 1000 * 5)
    ax.set_xticks(x, [f"{r.scenario}\n({r.dataset})" for r in scaling.itertuples()])
    style(ax, "Projected energy for larger datasets", "", "Energy (Wh, log scale)")
    ax.legend(frameon=False)
    save(fig, "env_scaling.png")


def plot_power(df: pd.DataFrame, outlier_w: float) -> None:
    d = df[df.runtime_s >= 1]
    hws = sorted(d.hardware.unique())
    fig, ax = plt.subplots(figsize=(8, 3.8))
    rng = np.random.default_rng(0)
    for i, hw in enumerate(hws):
        g = d[d.hardware == hw]
        jitter = rng.uniform(-0.15, 0.15, len(g))
        ax.scatter(g.implied_power_w, i + jitter, s=28, color=[MAUVE if o else VIOLET for o in g.outlier],
                   alpha=0.85, zorder=3)
    ax.axvline(outlier_w, color=GRAY, linestyle="--", linewidth=1)
    ax.text(outlier_w, 0.5, f" outlier threshold {outlier_w:.0f} W", fontsize=8, color=GRAY, va="center")
    ax.set_yticks(range(len(hws)), hws)
    style(ax, "Average power per run (energy / runtime)", "Implied power (W)")
    save(fig, "env_power_by_hardware.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outlier-w", type=float, default=300, help="implied power above this is flagged")
    p.add_argument("--fixed-kwh-per-run", type=float, default=None,
                   help="fixed cost per run for scaling; default = the majority-baseline run (no training)")
    p.add_argument("--epoch-ratio", type=float, default=1.0, help="H_new / H_current for scaled scenarios")
    p.add_argument("--run-ratio", type=float, default=1.0, help="R_new / R_current for scaled scenarios")
    p.add_argument("--ci-range", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                   help="carbon intensity range in gCO2e/kWh for the emissions sensitivity")
    args = p.parse_args()

    df = load_runs(args.outlier_w)
    stages = stage_table(df)
    models = model_table(df)
    baseline = df[df.model == "majority"].energy_kwh
    fixed = args.fixed_kwh_per_run if args.fixed_kwh_per_run is not None else (
        baseline.iloc[0] if len(baseline) else 0.0)
    scaling = scaling_table(df, fixed, args.epoch_ratio, args.run_ratio)

    training = df[df.part.isin(["A", "B", "C"])]
    total, adjusted = df.energy_kwh.sum(), df.energy_kwh_adjusted.sum()
    ci = config.CARBON_INTENSITY_G_PER_KWH
    summary = {
        "runs": len(df), "runs_by_type": df.run_type.value_counts().to_dict(),
        "runs_by_status": df.run_status.value_counts().to_dict(),
        "energy_method": df.method.value_counts().to_dict(),
        "total_runtime_s": df.runtime_s.sum(), "completed_epochs": int(df.epochs.fillna(0).sum()),
        "total_energy_kwh": total, "total_emissions_kgco2e": df.emissions_kgco2e.sum(),
        "carbon_intensity_gco2e_per_kwh": ci,
        "energy_range_kwh": [min(adjusted, total), max(adjusted, total)],
        "outliers": df[df.outlier][["experiment_id", "runtime_s", "energy_kwh", "implied_power_w"]].to_dict("records"),
        # every run is logged by protocol, so unreported exploratory energy is zero
        "wasted_compute_ratio": training[training.run_type == "failed"].energy_kwh.sum() / training.energy_kwh.sum(),
        "debug_share_of_training": training[training.run_type == "debug"].energy_kwh.sum() / training.energy_kwh.sum(),
        "fixed_kwh_per_run": fixed,
    }
    if args.ci_range:
        lo, hi = sorted(args.ci_range)
        summary["emissions_range_kgco2e"] = [min(adjusted, total) * lo / 1000, max(adjusted, total) * hi / 1000]
        summary["ci_range_gco2e_per_kwh"] = [lo, hi]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "runs.csv", index=False)
    stages.to_csv(OUT_DIR / "stage_summary.csv", index=False)
    models.to_csv(OUT_DIR / "model_summary.csv", index=False)
    scaling.to_csv(OUT_DIR / "scaling.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    plot_stages(stages)
    plot_models(models)
    plot_f1_vs_energy(models)
    plot_scaling(scaling)
    plot_power(df, args.outlier_w)

    print(f"{len(df)} runs, {total * 1000:.2f} Wh, {df.emissions_kgco2e.sum() * 1000:.3f} gCO2e "
          f"(range {summary['energy_range_kwh'][0] * 1000:.2f}-{summary['energy_range_kwh'][1] * 1000:.2f} Wh)")
    print(stages[["stage", "runs", "energy_kwh", "share"]].to_string(index=False))
    print(f"wasted-compute ratio {summary['wasted_compute_ratio']:.3f}; outliers: "
          f"{[o['experiment_id'] for o in summary['outliers']] or 'none'}")
    print(f"-> {OUT_DIR}, figures/env_*.png")


if __name__ == "__main__":
    main()
