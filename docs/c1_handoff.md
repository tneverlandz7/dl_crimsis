# C1 integrated review delivery

Reviewed on 2026-12-07 in `tneverlandz7/dl_crimsis`. This repository combines the team C1 masks and harness with Ted's models, runner and recorded experiments. It is prepared for personal review before any change to `JesonRamesh/Team4_CrisisMMD`.

## Sources and experiment design

- Team source: `JesonRamesh/Team4_CrisisMMD` main at `8882e8529af007092b8f16291c5666589a116dff`.
- Model/results source: `tneverlandz7/dl_crimsis`, `codex/part-c1-models` at `0c4ea75f819fbc1b47cecbbf6d5c7ac976509f6a`.
- Official Part A informative splits, training-only vocabulary, shared frozen `resnet18_imagenet1k_v1.pt` features. Cache SHA-256: `c8443e3e840cb487bfe121ab3e7ce3f88934eb2c3ad643f4c9705cc000baeb68`.
- Simple fusion trains on complete inputs with indicators. Modality dropout uses the same architecture with `p=0.50`, selected from a validation-only grid of 0.15, 0.30 and 0.50. The ablation removes the two indicators while retaining the selected dropout rate.
- Every variant zeros missing encoder outputs. The shared harness also blanks missing inputs, verifies `image_id` order and supplies the same committed masks to every seed/model. Mask SHA-256: `12cb6115f88ccd8abbd74cbf26260204ab0bc5bc03aa39cc7061002c413ba989`.
- Every checkpoint uses the best mean validation macro-F1 across `complete`, `image25`, `image50`, `text25` and `text50`, with patience 3. Final comparisons use seeds 0, 1 and 2.

## Included artifacts

| Item | Location / status |
|---|---|
| Three model variants and training entry | `src/models/missing.py`, `src/run_missing.py` |
| Fixed masks and evaluation | `masks/c1_masks.json`, `src/masks.py`, `src/missing.py` |
| Nine final runs | `results/C/informative/<model>/seed<k>/metrics.json` |
| Predictions and probabilities | 90 CSVs: dev/test × five conditions × nine runs |
| Learning curves | Nine final-run `learning_curve.png` files |
| Tables and robustness plot | `results/C/informative/{runs,summary}.csv`, `figures/C_informative_macro_f1_by_condition.png` |
| Condition confusion matrices | 15 `figures/C_informative_*_cm_test_median.png` files; one median-validation seed per model |
| Environment ledger | Original A/B rows plus 13 C1 rows in `env_tracker.csv`; 13 C1 records in `env_tracker_meta.jsonl` |
| Environment summaries | `results/env/` and `figures/env_*.png`, regenerated with C1 included |
| Hypothesis, tuning scores and interpretation | [Report notes](report_notes.md#part-c1--missing-modalities) |
| Preparation and CPU/full commands | [README](../README.md#part-c1-models-and-training) |

The saved results support a modest improvement when images are missing, not a general improvement across all conditions. The indicator ablation does not establish a consistent benefit from explicit indicators. The report notes retain these limitations.

## Checkpoints and remaining delivery

The original runs record these selected files, one per variant:

- `C-inf-fusion-s0-final-01.pt` (epoch 3).
- `C-inf-fusion-moddrop-s0-final-01.pt` (epoch 2).
- `C-inf-fusion-moddrop-noind-s0-final-01.pt` (epoch 2).

Their recorded hashes are in the [checkpoint table](report_notes.md#checkpoint-handoff). The files are absent from the integration checkout and their availability on the [team Drive](https://drive.google.com/drive/folders/1XVTn41aTaLCrW2QymZhw8sJ1cst_LEBN) is unverified. Retrieve the original files from the machine that ran C1, compare SHA-256 values, and upload them to the team's `checkpoints` folder. This part remains pending; weights, data and feature caches are excluded from Git.

Validation-only debug/search artifacts remain outside Git under `logs/`, as in the team workflow. The report notes retain the search scores and the environmental ledger retains all four validation-only runs. No additional coursework training run was used to build this integration.

## Rebuild from saved results

```powershell
python -m src.aggregate_c1
python -m src.env_report --ci-range 150 300
```

These commands only read saved results/logs and create tables or plots. They perform no inference and add no tracker rows. The C1 aggregator requires seeds 0/1/2 and all five conditions for every model present. `cm_seed` and `cm_selected_epoch` identify the run used for its five condition matrices; currently all three models use seed 0.

The two repositories have unrelated Git histories. Any later team integration should transfer the reviewed C1 changes onto the current team branch and preserve the team's existing work. Personal review approval does not by itself establish completion of the group's checkpoint, report or video submission.
