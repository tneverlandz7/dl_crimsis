"""Train and evaluate one Part C1 fusion variant on the informative splits."""

import argparse
import re
from pathlib import Path

import torch

from src import config
from src.data import align_image_features, encode_labels, load_image_features, load_split
from src.env_logger import EnvRun
from src.masks import TASK
from src.metrics import result_dir, save_json
from src.missing import (
    condition_loaders,
    condition_selector,
    evaluate_conditions,
    load_masks,
    run_record,
    save_condition_predictions,
)
from src.models.image import ImageEncoder
from src.models.missing import MissingFusionClassifier
from src.models.text import build_text_encoder
from src.text import Vocab
from src.train import make_loader, plot_learning_curves, train_model
from src.utils import count_trainable_params, get_device, set_seed

MODELS = ("fusion", "fusion_moddrop", "fusion_moddrop_noind")
TEXT_ENCODER = "textcnn"
MIN_FREQ = 2
LR = 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--modality-dropout", type=float)
    parser.add_argument("--seed", type=int, choices=config.SEEDS, default=0)
    parser.add_argument("--run-type", choices=["debug", "exploratory", "final"], default="debug")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--max-epochs", type=int, choices=range(1, config.MAX_EPOCHS + 1),
                        default=config.MAX_EPOCHS, metavar=f"1..{config.MAX_EPOCHS}")
    parser.add_argument("--features", type=Path, default=config.IMAGE_FEATURES)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.model == "fusion":
        if args.modality_dropout not in (None, 0):
            parser.error("fusion trains on complete inputs; use --modality-dropout 0")
        args.modality_dropout = 0.0
    elif args.modality_dropout is None or not 0 < args.modality_dropout <= 1:
        parser.error("modality-dropout models require --modality-dropout in (0, 1]")
    phase = {"debug": "dbg", "exploratory": "exp", "final": "final"}[args.run_type]
    prefix = f"C-inf-{args.model.replace('_', '-')}-s{args.seed}-{phase}"
    if not re.fullmatch(rf"{prefix}-[0-9]{{2}}", args.exp_id):
        parser.error(f"--exp-id must match {prefix}-NN")
    return args


def main() -> None:
    args = parse_args()
    final = args.run_type == "final"
    out_dir = (result_dir("C", TASK, args.model) / f"seed{args.seed}"
               if final else config.LOGS_DIR / args.exp_id)
    checkpoint = config.CHECKPOINTS_DIR / f"{args.exp_id}.pt"
    if (out_dir / "metrics.json").exists() or checkpoint.exists():
        raise SystemExit(f"Existing results or checkpoint for {args.model}, seed {args.seed}: {out_dir}")

    device = get_device(args.device)
    with EnvRun(
        args.exp_id, part="C", task=TASK, run_type=args.run_type, model=args.model,
        seed=args.seed, batch_size=config.BATCH_SIZE, device=device,
        cache_checkpoint_used=f"feature cache {args.features.name}; saves {checkpoint.name}",
    ) as run:
        set_seed(args.seed)
        masks = load_masks()
        mask_record = run_record()
        train_df = load_split(TASK, "train")
        dev_df = load_split(TASK, "dev")
        vocab = Vocab.build(train_df["tweet_text"], min_freq=MIN_FREQ)
        features, index, invalid = load_image_features(args.features)

        def tensors(df):
            images, present = align_image_features(df, features, index)
            if not present.all() or not invalid.isdisjoint(df["image_id"]):
                raise ValueError("At least one official example has no valid cached image feature")
            return {"text": vocab.encode_batch(df["tweet_text"]), "image": images,
                    "label": encode_labels(df, TASK)}

        train = tensors(train_df)
        train["image_avail"] = torch.ones(len(train_df))
        train["text_avail"] = torch.ones(len(train_df))
        train_loader = make_loader(train, shuffle=True, seed=args.seed)

        def loaders(df, split):
            return condition_loaders(tensors(df), masks, split, image_ids=df["image_id"], pad_id=vocab.pad_id)

        dev_loaders = loaders(dev_df, "dev")
        use_indicators = args.model != "fusion_moddrop_noind"
        text_encoder = build_text_encoder(TEXT_ENCODER, len(vocab), vocab.pad_id)
        model = MissingFusionClassifier(
            text_encoder, len(config.LABELS[TASK]), image_encoder=ImageEncoder(),
            modality_dropout=args.modality_dropout, use_indicators=use_indicators,
        )
        result = train_model(
            model, train_loader, dev_loaders["complete"], TASK, device, lr=LR, max_epochs=args.max_epochs,
            select_fn=condition_selector(dev_loaders, TASK, device),
        )
        run.update(examples_processed=len(train_df) * result.epochs_run, epochs=result.epochs_run,
                   val_macro_f1=f"{result.best_val_macro_f1:.4f}")
        settings = {
            "text_encoder": TEXT_ENCODER, "modality_dropout": args.modality_dropout,
            "use_indicators": use_indicators, "feature_cache": args.features.name, "vocab_size": len(vocab),
            "min_freq": MIN_FREQ, "max_tokens": config.MAX_TOKENS, "embed_dim": config.EMBED_DIM,
            "image_feature_dim": config.IMAGE_FEATURE_DIM, "image_out_dim": model.image_encoder.out_dim,
            "text_out_dim": text_encoder.out_dim, "hidden_dim": model.hidden_dim,
            "image_dropout": model.image_encoder.net[2].p, "fusion_dropout": model.classifier[2].p,
            "optimizer": "Adam", "lr": LR, "batch_size": config.BATCH_SIZE,
            "max_epochs": args.max_epochs, "patience": config.PATIENCE,
            "selection": "mean_validation_macro_f1_over_conditions",
        }
        summary = {
            "model": args.model, "task": TASK, "part": "C", "experiment_id": args.exp_id,
            "seed": args.seed, "run_type": args.run_type, "device": str(device), "config": settings,
            "trainable_params": count_trainable_params(model), "selected_epoch": result.selected_epoch,
            "epochs_run": result.epochs_run, "early_stopped": result.early_stopped,
            "train_time_s": result.train_time_s, "val_macro_f1": result.best_val_macro_f1,
            "history": result.history, **mask_record,
        }

        out_dir.mkdir(parents=True, exist_ok=True)
        summary["dev"], outputs = evaluate_conditions(model, dev_loaders, TASK, device)
        save_condition_predictions(dev_df, outputs, TASK, out_dir, "dev")
        if final:
            test_df = load_split(TASK, "test")
            summary["test"], outputs = evaluate_conditions(model, loaders(test_df, "test"), TASK, device)
            save_condition_predictions(test_df, outputs, TASK, out_dir, "test")
        plot_learning_curves(result.history, out_dir / "learning_curve.png",
                             title=f"{args.model} - Part C1 - seed {args.seed}",
                             selected_epoch=result.selected_epoch)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "vocab": vocab.itos, "labels": config.LABELS[TASK], "selected_epoch": result.selected_epoch,
            "model": args.model, "task": TASK, "seed": args.seed, "experiment_id": args.exp_id,
            "config": settings, **mask_record,
        }, checkpoint)
        save_json(summary, out_dir / "metrics.json")
        run.update(run_status="early_stopped" if result.early_stopped else "completed")

    print(f"{args.exp_id}: epoch {result.selected_epoch}/{result.epochs_run}, "
          f"mean validation macro-F1 {result.best_val_macro_f1:.4f}")
    for split in ("dev", "test") if final else ("dev",):
        print(f"  {split}: " + ", ".join(f"{c}={m['macro_f1']:.4f}" for c, m in summary[split].items()))
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
