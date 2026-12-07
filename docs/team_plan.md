# Remaining work plan

Parts A and B are complete (verified 2026-11-29: all runs recompute from their prediction files). Training runs on our own machines, as the brief describes. This file splits the remaining work.

| Brief section | Marks | Status |
|---|---|---|
| Part A | 30 | Done |
| Part B | 25 | Done |
| Part C (we chose C1, missing modalities) | 15 | Experiments complete in personal review repository; checkpoint delivery and team merge pending |
| Evaluation and error analysis | 15 | Mostly done: WP4 |
| Reproducibility | 10 | Partly done: WP3 |
| Communication (video) | 5 | At the end: WP5 |
| Environmental impact section | assessed in the report | Runs logged, analysis to do: WP2 |

## Order

1. **WP2a logger fix** and **WP1-a masks** first. Both block Part C training runs.
2. **WP1-b model code** can be written in parallel against the interface below, but runs only after step 1 is merged.
3. **WP3 and WP4** can start now; they do not depend on Part C.
4. Part C final runs, then **WP2b environmental report** (needs every run), then the WP3 code-freeze pass, then the video.

## WP1: Part C, C1 missing modalities

Brief: use Part A's official splits. Compare simple fusion with gated fusion or modality dropout, plus an ablation. Test complete inputs and 25%/50% missing images or text. Use identical fixed masks, zero missing representations and supply availability indicators. Tune on validation conditions; report macro-F1 for each condition.

**Default design** (change only by team agreement, before final runs):

- Task `informative`, Part A splits, TextCNN fusion (cheapest of the two Part A fusion variants; state this in the report).
- **Hypothesis:** training with modality dropout makes fusion more robust to missing inputs without a meaningful loss on complete inputs.
- **Baseline:** simple fusion (Part A architecture) with availability indicators, trained on complete inputs.
- **Improved:** the same model trained with modality dropout (each training example loses image or text with rate `p`, never both).
- **Ablation:** modality dropout without availability indicators.
- `p` is chosen from a small grid on validation conditions (exploratory runs, logged). Final runs: 3 models × seeds 0/1/2.
- **Conditions:** `complete`, `image25`, `image50`, `text25`, `text50`. Masks are nested (the 25% set is a subset of the 50% set), so 50% is strictly harder than 25%.
- **Model selection:** checkpoint chosen by mean validation macro-F1 over the five conditions, patience 3. Test conditions are used only for final evaluation.

**Shared interface** (agree on this before writing code):

```text
masks/c1_masks.json        committed; {split: {condition: {"image": [0/1 per row], "text": [0/1 per row]}}} for dev and test
batch["image_avail"]       float [B], 1 = available
batch["text_avail"]        float [B]
model                      zeroes a missing modality's encoder output, concatenates the two indicators (unless ablated), then classifies
evaluate_conditions(model, split, masks) -> {condition: compute_metrics(...)}
```

Outputs follow the existing layout: `results/C/informative/<model>/seed<k>/metrics.json`, with one `compute_metrics` block per condition, plus predictions per condition, a summary table of macro-F1 per condition (mean ± std) and one figure.

| Package | Owner | Work |
|---|---|---|
| **WP1-a** masks and evaluation | Ashraya | **Done (2026-12-01)**, branch `feature/part-c-masks`: seeded mask generator, `masks/c1_masks.json`, `evaluate_conditions`, mean-over-conditions selection hook for `train_model`, per-condition aggregation and figure. Usage in the README section "Part C1: masks and evaluation harness". |
| **WP1-b** models and runner | Ted | **Implemented and run; integrated for personal review (2026-12-07)**: indicator and zeroing logic, modality dropout, ablation, `src/run_missing.py`, three-rate validation search and 3 models × 3 final seeds. Results and condition confusion matrices are committed; selected checkpoint binaries and team merge remain pending. See [handoff status](c1_handoff.md). |

## WP2: Environmental impact (owner: Jeson)

- **WP2a, before any Part C run:** record whether each run's energy was measured by CodeCarbon or estimated by the fallback, plus the CodeCarbon version and component energies, in `env_tracker_meta.jsonl`. `env_tracker.csv` keeps its agreed columns.
- **WP2b, `src/env_report.py`:**
  - Table 1 by stage and Table 2 by model.
  - Wasted-compute ratio, F1/kWh, F1/kgCO₂e, marginal carbon cost against the majority baseline.
  - 10× and 100× scaling with fixed, data-dependent and experiment-dependent parts separated.
  - Uncertainty ranges, including the 768 W outlier (`B-hum-fusion-textcnn-s0-final-01`).
  - Matplotlib graphs to presentation standard.
  - Reruns (e.g. `A-inf-textcnn-s0-dbg-02`) explained in the report text.

## WP3: Reproducibility (owner: Eric)

- **One full-run script:** a cross-platform `scripts/reproduce.py` with exact CPU commands for Parts A, B and C.
- **Pinned versions:** `requirements-lock.txt` and the Python version.
- **README:**
  - a hardware table (Apple M4 Pro CPU; RTX 5060, 4060 and 5070 laptop GPUs)
  - configurations and seeds
  - checkpoint download location
  - a citations and licences section: CrisisMMD CC BY-NC-SA 4.0, torchvision ResNet18 weights, Ofli et al. and the author code, CodeCarbon, the AI-use statement
- **Clean-clone test** on CPU (adds debug rows to the tracker; agree before running).
- **Submission bundle** without raw images, the cache or checkpoints. Tidy the README at code freeze.

## WP4: Report figures and checks (owner: Eric)

- **`src/report_figures.py`:**
  - Part A model comparison (macro-F1 ± std, accuracy against published values)
  - Part B per-class F1, plain against weighted
  - rare-class correct counts
  - Part A complementarity
- **Check the four Part B error-analysis images** in `data_image/`. The current descriptions came from one teammate's inspection.
- **Training time:** the team decides whether to re-time final runs on one machine or to report times with their hardware.

## WP5: Video and report (everyone, after code freeze)

8–10 minute video covering design, comparisons, imbalance, Part C, limitations and each member's contribution. Report notes are in [report_notes.md](report_notes.md).

## Rules that still apply

- **Confirm before running:** say a run will write to `env_tracker.csv` and get agreement first.
- **Fresh experiment IDs:** use a new ID for every run and never delete a row.
- **Git:** merge feature branches into main locally.
- **Training data only:** fit any weights or vocabulary on training data only.
