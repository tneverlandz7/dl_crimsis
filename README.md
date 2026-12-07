# Team 4 – CrisisMMD Multimodal Disaster Classification

Shared environment for the CrisisMMD coursework (Parts A, B and C). It provides data loading, the image-feature cache, a text vocabulary, environmental run logging, and a shared training loop, metrics and text encoders (see [Shared training and evaluation interface](#shared-training-and-evaluation-interface)). Each owner implements their model on their feature branch.

**Remaining work and owners:** see [docs/team_plan.md](docs/team_plan.md) (Part C is C1, missing modalities).

## Repository layout

```
.
├── data/CrisisMMD_v2.0/     Raw dataset (git-ignored)
├── features/                Cached ResNet18 features (git-ignored)
├── checkpoints/             Model weights (git-ignored)
├── logs/                    Training logs (git-ignored)
├── results/                 Metrics, predictions (committed)
├── figures/                 Plots (committed)
├── src/
│   ├── config.py            Paths, labels, brief-defined hyperparameters, energy assumptions
│   ├── data.py              Split loading (IDs as strings), label encoding, image-feature alignment
│   ├── text.py              Tokeniser and training-only vocabulary (64-token limit)
│   ├── utils.py             Seeding, device selection, parameter counting
│   ├── env_logger.py        Environmental run logger
│   ├── cache_features.py    Frozen ResNet18 feature extraction
│   ├── metrics.py           Shared evaluation: metrics, prediction CSVs, confusion matrices
│   ├── train.py             Shared training loop (Adam, early stopping on val macro-F1)
│   ├── aggregate.py         Mean ± std across seeds, median-run confusion matrices
│   ├── baseline.py          Majority-class baseline
│   ├── run_text.py          Text-only experiments (TextCNN / BiLSTM)
│   ├── run_image.py         Image-only experiments on cached ResNet18 features
│   ├── run_fusion.py        Feature-fusion experiments (TextCNN / BiLSTM swap)
│   ├── masks.py             Part C1 fixed missing-modality masks (generator and checker)
│   ├── missing.py           Part C1 harness: availability indicators, per-condition evaluation, selection
│   ├── run_missing.py       Part C1 model training, validation search and final runs
│   ├── aggregate_c1.py      Part C1 per-condition summary and figure
│   └── models/
│       ├── text.py          TextCNN and BiLSTM encoders (swappable), text-only classifier
│       ├── image.py         Shared image encoder and image-only classifier
│       └── fusion.py        Shared feature-fusion classifier
├── masks/c1_masks.json      Part C1 fixed masks (committed)
├── tests/                   Harness checks on synthetic data
├── env_tracker.csv          Environmental log: one row per run
└── requirements.txt
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Windows/Linux with an NVIDIA GPU, install the CUDA build of PyTorch **before** the requirements; plain `pip install torch` on Windows gives a CPU-only build. RTX 50-series (Blackwell) GPUs need CUDA 12.8 or newer:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

```bash
export CARBON_INTENSITY_G_PER_KWH=207.05   # default: UK DESNZ 2024 annual average
```

## Dataset

Everyone downloads CrisisMMD v2.0 from the official Hugging Face repository, [QCRI/CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD) (about 1.9 GB, CC BY-NC-SA 4.0):

```bash
hf download QCRI/CrisisMMD --repo-type dataset --local-dir data/CrisisMMD_v2.0
```

The brief requires the official **agreed-label** splits (Part A 9,601 / 1,573 / 1,534; Part B 6,126 / 998 / 955). The Hugging Face JSON splits are the all-label splits (13,608 / 2,237 / 2,237) and must not be used for Parts A and B. Add the agreed-label TSVs from the official CrisisMMD data-split release (brief reference [1]). The official site (`crisisnlp.qcri.org`) is offline, so use the Internet Archive copy of the official zip:

```bash
curl -L -o agreed.zip "http://web.archive.org/web/20250715040913id_/https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip"
unzip agreed.zip 'crisismmd_datasplit_agreed_label/*.tsv' -d data/CrisisMMD_v2.0
```

The all-label splits (needed for Part C3) are archived at the same path as `crisismmd_datasplit_all.zip` (snapshot `20250715063618`). An unauthenticated `hf download` can stop partway with a `401 Unauthorized` error; re-run the same command and it resumes.

The layout should then be:

```
data/CrisisMMD_v2.0/
├── data_image/                           from Hugging Face
├── crisismmd_datasplit_agreed_label/     task_{informative,humanitarian}_text_img_agreed_lab_{train,dev,test}.tsv
└── ...                                   remaining Hugging Face files
```

Image paths in the TSVs (`data_image/<event>/<date>/<id>.jpg`) match the Hugging Face layout. Set `CRISISMMD_ROOT` if the data lives elsewhere.

## Shared image-feature cache

Do not regenerate the cache. Download the shared file from the team drive into `features/` and verify it:

```bash
shasum -a 256 features/resnet18_imagenet1k_v1.pt
# c8443e3e840cb487bfe121ab3e7ce3f88934eb2c3ad643f4c9705cc000baeb68
chmod 444 features/resnet18_imagenet1k_v1.pt   # read-only
```

| Property | Value |
|---|---|
| Images | 18,082 (every image in CrisisMMD v2.0; covers all Part A, B and C splits) |
| Features | `float32 [18082, 512]`, ResNet18 `IMAGENET1K_V1`, eval mode, torchvision transforms |
| Invalid images | 0 |
| Size | 37.6 MB |
| Logged as | `FEAT-resnet18-all-final-01` in `env_tracker.csv` |

The file is a dict with `image_id` (list of strings), `features`, `invalid` and `weights`; load it with `src.data.load_image_features()`. It was generated with:

```bash
python -m src.cache_features --all-images --num-workers 4 --exp-id FEAT-resnet18-all-final-01
```

## Using the shared modules

```python
from src.data import load_split, encode_labels, load_image_features, align_image_features
from src.text import Vocab

train = load_split("informative", "train")
vocab = Vocab.build(train["tweet_text"])                    # training split only
x_text = vocab.encode_batch(train["tweet_text"])            # [N, 64]
y = encode_labels(train, "informative")
feats, index, invalid = load_image_features()
x_img, has_img = align_image_features(train, feats, index)  # [N, 512], [N]
```

## Shared training and evaluation interface

Use these for every learned model (text-only, image-only, fusion, Part B, Part C) so all comparisons use identical training, model selection and metrics. [src/run_text.py](src/run_text.py) is a complete worked example to copy for a new model.

**Model contract.** A model's `forward` takes a batch **dict** and returns logits `[B, num_classes]`. Keys are whatever you put into the loader; the conventions are `"text"` (token IDs `[B, 64]`, long), `"image"` (cached features `[B, 512]`, float) and `"label"` (`[B]`, long).

**Text encoders** ([src/models/text.py](src/models/text.py)). TextCNN and BiLSTM have the same interface and output size, so the fusion swap only changes the name:

```python
from src.models.text import build_text_encoder, TEXT_OUT_DIM   # TEXT_OUT_DIM = 300

encoder = build_text_encoder("textcnn", vocab_size=len(vocab), pad_id=vocab.pad_id)   # or "bilstm"
features = encoder(batch["text"])                               # [B, 300] = encoder.out_dim
```

| Encoder | Architecture | Output |
|---|---|---|
| `textcnn` | 128-d embedding → Conv1d with filter sizes 3/4/5 × 100 filters → ReLU → max-over-time | 300 |
| `bilstm` | 128-d embedding → one-layer BiLSTM, 150 per direction, padding ignored → [last fwd; last bwd] | 300 |

Text-only defaults: dropout 0.5 before the classifier, Adam lr 1e-3, vocabulary = training tokens seen at least twice (`min_freq=2`, 6,560 tokens for Part A).

**Feature fusion** ([src/models/fusion.py](src/models/fusion.py)). Both variants reuse the shared image branch and classifier; only the text encoder changes:

```text
cached ResNet18 [512] -> ImageEncoder [256] --+
                                                   +-> concatenate [556] -> Linear [128] -> ReLU -> Dropout -> classes
tweet tokens [64] -> TextCNN or BiLSTM [300] -----+
```

The default image and fusion dropout rates are 0.5. Keep the image branch, 128-unit fusion layer, optimiser and training budget unchanged for the TextCNN/BiLSTM comparison.

**Training and evaluation** ([src/train.py](src/train.py), [src/metrics.py](src/metrics.py)):

```python
from src.train import make_loader, train_model, predict, plot_learning_curves
from src.metrics import compute_metrics, save_predictions, save_json, result_dir
from src.utils import set_seed, count_trainable_params, get_device

set_seed(seed)                                                  # before building the model
train_loader = make_loader({"text": x_text, "image": x_img, "label": y}, shuffle=True, seed=seed)
dev_loader = make_loader({"text": x_text_dev, "image": x_img_dev, "label": y_dev})

result = train_model(model, train_loader, dev_loader, task, device)   # restores best-validation weights
# result.selected_epoch, .best_val_macro_f1, .epochs_run, .early_stopped, .train_time_s, .history

preds, probs, _ = predict(model, test_loader, device)
metrics = compute_metrics(y_test, preds, task)                  # accuracy, macro/weighted F1, per-class, confusion matrix
save_predictions(test_df, preds, probs, task, out_dir / "predictions_test.csv")
```

- `train_model` follows the brief: Adam, batch size 64, at most 20 epochs, checkpoint chosen by validation macro-F1, patience 3.
- **Part B imbalance (team choice: class-weighted cross-entropy).** Use `w = class_weights(train_tensors["label"], num_classes)` from `src/train.py` (balanced weights `n / (C * n_c)` from training labels only) and pass `criterion=nn.CrossEntropyLoss(weight=w)` to `train_model`. Keep everything else unchanged. Add `--loss {ce,weighted}` to the runner, write weighted runs to `<model>_weighted/` and use a `-w-` experiment ID, e.g. `B-hum-image-w-s0-final-01` ([src/run_image.py](src/run_image.py) is the reference).
- Evaluate on **test only in final runs**. Debug and exploratory runs should use validation only.

**Results layout.** Final runs write to `results/<part>/<task>/<model>/seed<k>/`:

- `metrics.json` with at least `model`, `seed`, `experiment_id`, `val_macro_f1`, `selected_epoch`, `trainable_params`, `train_time_s`, `dev` and `test` (the last two from `compute_metrics`).
- `predictions_dev.csv`, `predictions_test.csv` and `learning_curve.png`.

`python -m src.aggregate --part A --task informative` then picks up every model in that folder and writes `summary.csv` (mean ± std over seeds), `runs.csv` (one row per run) and the test confusion matrix of each model's median-validation run in `figures/`. Name model folders distinctly, e.g. `image_only`, `fusion_textcnn`, `fusion_bilstm`.

**Commands:**

```bash
python -m src.baseline --task informative --exp-id A-inf-majority-s0-final-01
python -m src.run_text --task informative --encoder textcnn --seed 0 --run-type debug --exp-id A-inf-textcnn-s0-dbg-03
python -m src.run_text --task informative --encoder bilstm --seed 1 --run-type final --exp-id A-inf-bilstm-s1-final-01
python -m src.run_image --task informative --seed 0 --run-type final --exp-id A-inf-image-s0-final-01
python -m src.run_fusion --task informative --encoder textcnn --seed 0 --run-type debug --exp-id A-inf-fusion-textcnn-s0-dbg-01
python -m src.run_fusion --task informative --encoder textcnn --seed 0 --run-type final --exp-id A-inf-fusion-textcnn-s0-final-01
python -m src.run_fusion --task informative --encoder bilstm --seed 1 --run-type final --exp-id A-inf-fusion-bilstm-s1-final-01
python -m src.aggregate --part A --task informative
python -m src.run_image --task humanitarian --seed 0 --run-type final --exp-id B-hum-image-s0-final-01
python -m src.run_image --task humanitarian --loss weighted --seed 0 --run-type final --exp-id B-hum-image-w-s0-final-01
python -m src.aggregate --part B --task humanitarian
```

Every run is logged to `env_tracker.csv` automatically. Experiment IDs must be unique, so increase the final number for a repeat run.

The text-only, image-only and fusion runners use the same command pattern. Run each final learned-model variant with `--seed 0`, `--seed 1` and `--seed 2`, updating the `--exp-id` to match the model and seed. Some example IDs are already recorded; check `env_tracker.csv` and use a new final suffix for a repeat. All three runners select an available CUDA GPU automatically and otherwise use CPU; append `--device cpu` to run on CPU. Fusion uses the same shared defaults: Adam, learning rate `1e-3`, batch size 64, at most 20 epochs and early-stopping patience 3. Replace only `--encoder textcnn` with `--encoder bilstm` for the fusion architecture comparison.

**Current Part A results:** `results/A/informative/summary.csv` holds the majority baseline plus every learned model (3 seeds each). Test macro-F1 is `0.7899 +/- 0.0067` for text-only TextCNN, `0.7923 +/- 0.0072` for text-only BiLSTM, `0.8069 +/- 0.0071` for image-only, `0.8566 +/- 0.0078` for Fusion TextCNN, and `0.8597 +/- 0.0057` for Fusion BiLSTM.

**Current Part B results:** `results/B/humanitarian/summary.csv` (3 seeds each, test set):

| Model | Macro-F1 | Weighted-F1 | Accuracy | affected_individuals correct (/9) | Checkpoint (median validation) |
|---|---|---|---|---|---|
| Image-only | 0.5805 ± 0.0046 | 0.7607 ± 0.0017 | 0.7707 ± 0.0010 | 0, 0, 0 | `B-hum-image-s2-final-01.pt` |
| Image-only, weighted | 0.6165 ± 0.0017 | 0.7313 ± 0.0027 | 0.7190 ± 0.0040 | 8, 7, 5 | `B-hum-image-w-s2-final-01.pt` |
| Text-only TextCNN | 0.5456 ± 0.0392 | 0.7120 ± 0.0117 | 0.7211 ± 0.0087 | 0, 2, 0 | `B-hum-textcnn-s0-final-01.pt` |
| Text-only TextCNN, weighted | 0.5718 ± 0.0159 | 0.7114 ± 0.0089 | 0.7106 ± 0.0063 | 1, 3, 2 | `B-hum-textcnn-w-s0-final-01.pt` |
| Text-only BiLSTM | 0.5640 ± 0.0272 | 0.7145 ± 0.0072 | 0.7180 ± 0.0058 | 0, 1, 2 | `B-hum-bilstm-s2-final-01.pt` |
| Text-only BiLSTM, weighted | 0.5805 ± 0.0116 | 0.7037 ± 0.0067 | 0.6998 ± 0.0058 | 2, 3, 2 | `B-hum-bilstm-w-s2-final-01.pt` |
| Fusion TextCNN | 0.6678 ± 0.0511 | 0.8192 ± 0.0016 | 0.8234 ± 0.0022 | 3, 0, 0 | `B-hum-fusion-textcnn-s0-final-01.pt` |
| Fusion TextCNN, weighted | 0.7185 ± 0.0048 | 0.8164 ± 0.0092 | 0.8157 ± 0.0100 | 4, 3, 4 | `B-hum-fusion-textcnn-w-s0-final-01.pt` |
| Fusion BiLSTM | 0.6587 ± 0.0331 | 0.7985 ± 0.0116 | 0.8010 ± 0.0121 | 2, 3, 0 | `B-hum-fusion-bilstm-s1-final-01.pt` |
| Fusion BiLSTM, weighted | 0.6881 ± 0.0304 | 0.8109 ± 0.0082 | 0.8101 ± 0.0100 | 2, 3, 3 | `B-hum-fusion-bilstm-w-s2-final-01.pt` |

**Fusion handoff:** [TextCNN fusion results](results/A/informative/fusion_textcnn/), [BiLSTM fusion results](results/A/informative/fusion_bilstm/) and the [six-case error analysis](results/A/informative/fusion_error_analysis.md) accompany the shared source and result formats. The recorded fusion runs used an NVIDIA GeForce RTX 4060 Laptop GPU, an Intel processor with 32 logical threads and approximately 17 GB RAM; cross-hardware training times should be interpreted with that context.

**Selected Part A fusion checkpoints:** provide one checkpoint for each fusion variant, following the existing per-model text/image handoff and experiment-ID filenames. Use each variant's median-validation run (the `cm_seed` in `summary.csv`), then retain that run's best-validation epoch. This keeps the delivered checkpoints aligned with the confusion-matrix runs.

| Model | Checkpoint | Seed | Selected epoch | Validation macro-F1 |
|---|---|---|---|---|
| Fusion TextCNN | `A-inf-fusion-textcnn-s0-final-01.pt` | 0 | 1 | 0.8411893418 |
| Fusion BiLSTM | `A-inf-fusion-bilstm-s0-final-01.pt` | 0 | 2 | 0.8478592615 |

The configurations and scores are in the matching [TextCNN metrics](results/A/informative/fusion_textcnn/seed0/metrics.json) and [BiLSTM metrics](results/A/informative/fusion_bilstm/seed0/metrics.json). Checkpoint selection uses validation scores only; the test-set mean and standard deviation still include all three seeds for each variant.

Both files are prepared for upload to the `checkpoints` subfolder of the [team Drive folder](https://drive.google.com/drive/folders/1XVTn41aTaLCrW2QymZhw8sJ1cst_LEBN); upload availability must be confirmed there. After downloading, place them in `checkpoints/`. Continue to reuse `features/resnet18_imagenet1k_v1.pt` from the shared cache resource and verify the cache checksum above. Checkpoints, feature caches and raw data remain outside Git, as for the text-only and image-only models.

## Part B: text-only and fusion

Image-only, text-only (TextCNN and BiLSTM), and fusion (both text encoders) are complete for Part B, each with ordinary and class-weighted cross-entropy. All runners use `--loss {ce,weighted}` and the shared training and evaluation interface.

Text and image are strong on different classes (test F1, plain loss): text leads on `rescue_volunteering_or_donation_effort` (0.65–0.67 vs 0.55 for image), image leads on `infrastructure_and_utility_damage` (0.75 vs 0.53–0.55) and `other_relevant_information`. Weighting gives text a smaller macro-F1 gain (+0.02–0.03) and fewer extra `affected_individuals` hits (1–3/9) than image (5–8/9), but halves the text models' seed variance.

**Imbalance method (team choice): class-weighted cross-entropy.** Part B asks for ordinary cross-entropy versus one imbalance intervention, with the fusion architecture and training budget held fixed. Applying the same intervention to text-only, image-only and fusion lets us compare how each modality handles the rare class.

```python
from src.train import class_weights
w = class_weights(train_tensors["label"], len(config.LABELS[task]))
result = train_model(..., criterion=nn.CrossEntropyLoss(weight=w))
```

- Use the shared helper instead of computing weights yourself. It uses training labels only, as the brief requires.
- Change nothing else: keep the architecture, optimiser, batch size, epoch limit, patience and seeds 0/1/2 the same as your plain run.
- Fusion writes weighted runs to `results/B/humanitarian/fusion_<encoder>_weighted/` and puts `-w-` in the experiment ID (e.g. `B-hum-fusion-textcnn-w-s0-final-01`), matching [src/run_image.py](src/run_image.py).
- Run both `ce` and `weighted`, then `python -m src.aggregate --part B --task humanitarian`.
- Every run adds a row to `env_tracker.csv`. Upload each model's median-validation checkpoint to the Drive.

Full Part B fusion reproduction in PowerShell, from the activated environment (append `--device cpu` to each runner command for CPU):

```powershell
foreach ($seed in 0..2) {
    python -m src.run_fusion --task humanitarian --encoder textcnn --loss ce --seed $seed --run-type final --exp-id "B-hum-fusion-textcnn-s${seed}-final-01"
    python -m src.run_fusion --task humanitarian --encoder textcnn --loss weighted --seed $seed --run-type final --exp-id "B-hum-fusion-textcnn-w-s${seed}-final-01"
    python -m src.run_fusion --task humanitarian --encoder bilstm --loss ce --seed $seed --run-type final --exp-id "B-hum-fusion-bilstm-s${seed}-final-01"
    python -m src.run_fusion --task humanitarian --encoder bilstm --loss weighted --seed $seed --run-type final --exp-id "B-hum-fusion-bilstm-w-s${seed}-final-01"
}
python -m src.aggregate --part B --task humanitarian
```

These IDs are already used; increase the final suffix for a new run and retain its environmental log. Fusion's cached ResNet18 vectors are loaded from `features/resnet18_imagenet1k_v1.pt`; no feature extraction is required. The four selected fusion checkpoints are local in `checkpoints/drive_handoff/PartB_fusion/`, one per architecture/loss variant. Their median-validation seeds are 0, 0, 1 and 2 in table order. Upload those four `.pt` files separately to the `checkpoints` subfolder of the [team Drive folder](https://drive.google.com/drive/folders/1XVTn41aTaLCrW2QymZhw8sJ1cst_LEBN); Git ignores them, and Drive availability has not been independently verified. The test confusion matrices are in `figures/B_humanitarian_fusion_*_cm_test_median.png`.

**Observed imbalance trade-off.** Ordinary cross-entropy finds some `affected_individuals` cases in fusion, unlike image-only, but its count varies across seeds. Weighting raises TextCNN fusion macro-F1 by 0.0508 and its rare-class correct count from 3/0/0 to 4/3/4, while average accuracy falls by 0.0077 and `not_humanitarian` F1 falls from 0.861 to 0.848. BiLSTM fusion macro-F1 rises by 0.0294 with weighting, while accuracy rises by 0.0091. The test rare class has only nine examples, so interpret these differences with that sample size. Per-class and four-error notes are in [docs/report_notes.md](docs/report_notes.md).

## Part C1: masks and evaluation harness

Shared pieces for the missing-modality experiment (design in [docs/team_plan.md](docs/team_plan.md), WP1). The model code and runner (WP1-b) build on these.

**Fixed masks, [masks/c1_masks.json](masks/c1_masks.json)** (committed; generated by [src/masks.py](src/masks.py), seed 2026). One mask per condition for the Part A `informative` dev and test splits, `1` = available, `0` = missing:

| Condition | Images missing (dev / test) | Text missing (dev / test) |
|---|---|---|
| `complete` | 0 / 0 | 0 / 0 |
| `image25`, `image50` | 393 / 384, 786 / 767 | 0 |
| `text25`, `text50` | 0 | 393 / 384, 786 / 767 |

- **Identical for every model and seed.** Every run records the file's SHA-256 (`run_record()`); `src.aggregate_c1` refuses runs made with different masks.
- **Stratified by label**, so each class loses the same share and a condition does not change the class balance.
- **Nested**: every row missing at 25% is also missing at 50%, so 50% is strictly harder.
- Image and text masks are drawn independently; no row ever loses both modalities.
- Rows are keyed by `image_id`, and the harness checks that your rows are in the same order as the masks.
- `python -m src.masks --check` verifies the file against the TSVs and the generator. Do not regenerate it once Part C runs exist.

**Harness, [src/missing.py](src/missing.py):**

```python
from src.missing import load_masks, condition_loaders, condition_selector, evaluate_conditions, \
    save_condition_predictions, run_record

masks = load_masks()
base = {"text": x_text_dev, "image": x_img_dev, "label": y_dev}          # complete tensors, TSV row order
dev_loaders = condition_loaders(base, masks, "dev", image_ids=dev_df["image_id"], pad_id=vocab.pad_id)
test_loaders = condition_loaders(base_test, masks, "test", image_ids=test_df["image_id"], pad_id=vocab.pad_id)

result = train_model(model, train_loader, dev_loaders["complete"], "informative", device,
                     select_fn=condition_selector(dev_loaders, "informative", device))

dev_metrics, _ = evaluate_conditions(model, dev_loaders, "informative", device)
test_metrics, outputs = evaluate_conditions(model, test_loaders, "informative", device)   # final runs only
save_condition_predictions(test_df, outputs, "informative", out_dir, "test")
```

- Each condition's batches carry `image_avail` and `text_avail` (float `[B]`, `1` = available). **The model must zero a missing modality's encoder output** and, unless it is the ablation, use the two indicators.
- As a safeguard the harness also blanks missing inputs (image features → 0, tokens → padding), so nothing from a missing modality can reach a model. Pass `blank_inputs=False` to turn this off.
- **Model selection:** `select_fn=condition_selector(...)` picks the checkpoint by mean validation macro-F1 over the five conditions (patience 3). `result.best_val_macro_f1` is then that mean; log it as `val_macro_f1`. Without `select_fn`, `train_model` behaves exactly as in Parts A and B.
- Training data is not masked by the harness. The baseline trains on complete inputs (`image_avail` = `text_avail` = 1); modality dropout is applied in training by the model or runner.

**Results layout** for `python -m src.aggregate_c1`: `results/C/informative/<model>/seed<k>/metrics.json` with

```text
model, seed, experiment_id, val_macro_f1 (mean over dev conditions), selected_epoch, trainable_params, train_time_s,
dev:  {condition: compute_metrics(...)},  test: {condition: compute_metrics(...)},
**run_record()   ->  mask_file, mask_sha256, conditions
```

plus `predictions_{dev,test}_<condition>.csv` and `learning_curve.png`. Model folders are `fusion` (baseline), `fusion_moddrop` (improved) and `fusion_moddrop_noind` (ablation); other names work too. The aggregator checks that each model has seeds 0, 1 and 2 and all five dev/test conditions. It writes `results/C/informative/summary.csv` (macro-F1 per condition, mean ± std, the drop from `complete`, `cm_seed` and `cm_selected_epoch`), `runs.csv`, and `figures/C_informative_macro_f1_by_condition.png`. It also writes five test confusion matrices per model as `figures/C_informative_<model>_<condition>_cm_test_median.png`. One seed per model is chosen by median validation mean across conditions (ties use the lowest seed), then used for all five matrices.

**Tests:** `python -m tests.test_c1_harness` checks the masks, input blanking, row alignment, condition-based selection and the aggregation, using synthetic data only (no `env_tracker.csv` rows).

## Part C1: models and training

The hypothesis is that training with modality dropout improves robustness when an input is missing while retaining performance with complete inputs. All variants reuse the Part A TextCNN, the shared 512 → 256 image projection and the 128-unit MLP. Each model zeros the encoder output for a missing modality. The indicators, when included, are appended in image/text order.

| Model | Training inputs | Classifier inputs |
|---|---|---|
| `fusion` | Complete | 556 features + 2 availability indicators |
| `fusion_moddrop` | One modality missing with probability `p` | 556 features + 2 availability indicators |
| `fusion_moddrop_noind` | Same training dropout probability | 556 features |

Dropout chooses image and text with equal probability conditional on dropping, and never drops both. It affects training only. At evaluation all three variants use the same committed masks. The checkpoint for each seed is selected by mean validation macro-F1 across all five conditions, with patience 3.

Before running any of the commands below, agree on the experiment IDs with the team. Run the validation-only search at seed 0 and select the highest five-condition validation mean, breaking an exact tie in favour of the lower `p`. The same selected probability is used for all seeds of both dropout variants. Use the Part A agreed-label TSVs and the team ResNet18 cache. Append `--device cpu` for CPU execution.

```powershell
python -m src.run_missing --model fusion_moddrop --modality-dropout 0.15 --seed 0 --run-type exploratory --exp-id C-inf-fusion-moddrop-s0-exp-01
python -m src.run_missing --model fusion_moddrop --modality-dropout 0.30 --seed 0 --run-type exploratory --exp-id C-inf-fusion-moddrop-s0-exp-02
python -m src.run_missing --model fusion_moddrop --modality-dropout 0.50 --seed 0 --run-type exploratory --exp-id C-inf-fusion-moddrop-s0-exp-03
$selected = Get-ChildItem logs/C-inf-fusion-moddrop-s0-exp-0[1-3]/metrics.json | ForEach-Object {
    Get-Content -Raw $_.FullName | ConvertFrom-Json
} | Sort-Object @{Expression='val_macro_f1';Descending=$true}, @{Expression={$_.config.modality_dropout}} |
    Select-Object -First 1
$p = $selected.config.modality_dropout.ToString([Globalization.CultureInfo]::InvariantCulture)
foreach ($seed in 0..2) {
    python -m src.run_missing --model fusion --seed $seed --run-type final --exp-id "C-inf-fusion-s${seed}-final-01"
    python -m src.run_missing --model fusion_moddrop --modality-dropout $p --seed $seed --run-type final --exp-id "C-inf-fusion-moddrop-s${seed}-final-01"
    python -m src.run_missing --model fusion_moddrop_noind --modality-dropout $p --seed $seed --run-type final --exp-id "C-inf-fusion-moddrop-noind-s${seed}-final-01"
}
python -m src.aggregate_c1
```

Validation-only run artifacts go to `logs/<experiment-id>/`. Final per-condition metrics and predictions are saved under `results/C/informative/`, and checkpoints go to `checkpoints/<experiment-id>.pt`. Use unused experiment IDs and a fresh results directory for a repeat of the full procedure. Checkpoints include the vocabulary, model settings, class order and mask hash. Keep checkpoint binaries outside Git and share them via the team Drive. Each run appends to both `env_tracker.csv` and `env_tracker_meta.jsonl`.

The recorded validation search selected `p=0.50`. See the [C1 report notes](docs/report_notes.md#part-c1--missing-modalities) for the tuning scores, final comparison and checkpoint checksums.

**Review the integrated C1 delivery:** [handoff status](docs/c1_handoff.md), [three-seed results](results/C/informative/summary.csv) and [robustness figure](figures/C_informative_macro_f1_by_condition.png). This personal repository combines the team mask/harness with the three trained variants. The three selected checkpoint filenames and SHA-256 values are recorded in the report notes; their binaries are absent from this checkout and Drive availability has not been verified. Do not treat the checkpoint handoff as complete until the files can be downloaded and their hashes checked.

To rebuild tables and figures from the saved results (no training, inference or new tracker rows):

```powershell
python -m src.aggregate_c1
python -m src.env_report --ci-range 150 300
```

The synthetic checks are `python -m tests.test_c1_models` and `python -m tests.test_c1_harness`. They check representation zeroing, training-only modality dropout, fixed masks, selection, aggregation and confusion-matrix selection; they do not append to the environmental tracker.

## Environmental protocol

> **No code is merged into `main` unless every run behind it (debug, exploratory, final and failed) is logged in `env_tracker.csv` with runtime and energy.** Never delete rows.

`EnvRun` also writes one line per run to `env_tracker_meta.jsonl`: whether energy was measured by CodeCarbon (with CPU/GPU/RAM components and version) or estimated by the fallback (with its assumptions). Commit it with the tracker. Rows logged before this file existed are classified by `env_report` by checking them against the fallback formula. CodeCarbon samples power every second (its 15 s default is longer than most of our runs and produced four implausible readings in Part B).

**Report tables and graphs:** `python -m src.env_report --ci-range 150 300` reads the tracker (no new rows). It writes `results/env/` (energy by stage, energy and F1 per model, 10× and 100× scaling, wasted-compute ratio, outliers) and `figures/env_*.png`. Re-run it after new runs. Runs whose implied power is above 300 W are flagged as measurement outliers and kept in the totals; `summary.json` gives the total with them replaced as a sensitivity range.

### Confirm before running

Every run adds a permanent row to `env_tracker.csv`, so decide whether a run is needed **before** starting it.

- Before any command that trains, evaluates or extracts features (`src.baseline`, `src.run_text`, `src.cache_features` and any new run script), state which runs will be logged (experiment ID, run type, purpose) and confirm they are wanted.
- **AI coding assistants must ask the team member for explicit approval before executing any such command**, listing each experiment ID and noting that it will be written to `env_tracker.csv`. Never run verification, reproduction or "quick check" runs without that approval.
- Commands that only read existing results (`src.aggregate`, plotting from saved files) do not create rows and need no confirmation.

Wrap each run in `EnvRun`. It measures energy with CodeCarbon (falling back to the guidance §5.2 estimate), computes emissions, and appends a row on exit, including when the run crashes or is interrupted.

```python
from src.env_logger import EnvRun

with EnvRun("A-inf-textcnn-s0-dbg-01", part="A", task="informative", run_type="debug",
            model="textcnn", seed=0, batch_size=64) as run:
    ...  # training
    run.update(examples_processed=9601, epochs=12, val_macro_f1=0.78,
               run_status="early_stopped")
```

For runs outside Python code (e.g. a notebook cell), log manually:

```bash
python -m src.env_logger --experiment-id A-inf-textcnn-s0-dbg-02 --part A --task informative \
  --run-type debug --model textcnn --runtime-s 84 --run-status completed
```

- **Columns:** experiment ID, part, task, run type, model, seed, examples processed, epochs, batch size, device, runtime (s), energy (kWh), carbon intensity (gCO₂e/kWh), emissions (kgCO₂e), validation macro-F1, run status, cache/checkpoint used.
- **Experiment ID:** `<part>-<task>-<model>-s<seed>-<dbg|exp|final>-<nn>`. Must be unique.
- **run_type:** `debug`, `exploratory`, `final`, `failed`
- **run_status:** `completed`, `early_stopped`, `failed`, `interrupted`

## Git workflow

Feature-branch workflow. Each member works on their own branch and merges it into `main` when it is ready.

| Branch | Scope |
|---|---|
| `feature/part-a-baseline` | Majority-class baseline and metrics |
| `feature/part-a-textcnn` | Text-only models |
| `feature/part-a-image-only` | Image-only model on cached features |
| `feature/part-a-fusion` | Fusion model and TextCNN/BiLSTM swap |

Parts B and C follow the same pattern (`feature/part-b-<scope>`, `feature/part-c-<scope>`), with branches agreed when each phase starts.

```bash
git checkout main && git pull
git checkout -b feature/part-a-textcnn

git add src/ env_tracker.csv
git commit -m "Add TextCNN text-only model"

git push -u origin feature/part-a-textcnn

# merge into main when ready
git checkout main && git pull
git merge feature/part-a-textcnn
git push origin main
```

Merge locally with Git, not through the GitHub web interface: `env_tracker.csv` uses Git's union merge driver, so concurrent log rows combine automatically during a local merge.

**Before merging into `main`:**
- Every run from the branch is in `env_tracker.csv`.
- Vocabulary and any class weights are fitted on training data only.
- No data, feature caches or checkpoints are committed.


