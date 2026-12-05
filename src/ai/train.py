"""
Train RadarCNN on the simulated micro-Doppler dataset.

The training loop (one "epoch" = the AI sees every training image once):
  1. Forward  : the model guesses the class of a batch of images
  2. Loss     : cross-entropy measures how wrong the guesses are
  3. Backward : compute how each weight should change to reduce the loss
  4. Update   : the AdamW optimiser changes the weights a little
After every epoch the model is checked on the VALIDATION split (images it does not train on).
The best model (lowest validation loss) is saved. Training stops early when validation
stops improving for `patience` epochs (the model has learnt what it can; more would overfit).

Run from the project root:
    .venv\\Scripts\\python -m src.ai.train                   (spectrogram + speed + RCS)
    .venv\\Scripts\\python -m src.ai.train --mode image      (spectrogram only)
    .venv\\Scripts\\python -m src.ai.train --mode features   (speed + RCS only)
"""

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src.ai.data import DEFAULT_DATASET, make_loaders
from src.ai.model import RadarCNN, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def set_seed(seed: int) -> None:
    """Same seed -> same result every run (reproducible experiments)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, optimizer=None, n_classes: int = 4) -> tuple[float, float, float]:
    """
    One pass over a split. Trains when an optimizer is given, otherwise only evaluates.
    Returns loss, accuracy and BALANCED accuracy (average of the per-class accuracies,
    fair when one class has many more samples than the others).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    class_correct, class_count = np.zeros(n_classes), np.zeros(n_classes)
    with torch.set_grad_enabled(training):
        for x, f, y in loader:
            logits = model(x, f)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            hit = (logits.argmax(dim=1) == y).numpy()
            correct += hit.sum()
            count += len(y)
            np.add.at(class_correct, y.numpy(), hit)
            np.add.at(class_count, y.numpy(), 1)
    seen = class_count > 0
    return total_loss / count, correct / count, float(np.mean(class_correct[seen] / class_count[seen]))


def plot_history(history: dict, path: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, history["train_loss"], "o-", label="train")
    ax1.plot(epochs, history["val_loss"], "o-", label="validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (lower is better)")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(epochs, np.array(history["train_acc"]) * 100, "o-", label="train")
    ax2.plot(epochs, np.array(history["val_acc"]) * 100, "o-", label="validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy [%]")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)
    best = int(np.argmin(history["val_loss"]))
    for ax in (ax1, ax2):
        ax.axvline(best + 1, color="gray", ls="--", lw=1)
    fig.suptitle("Training progress (dashed line = saved best model)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def train(dataset: Path, epochs: int, lr: float, batch_size: int, patience: int, seed: int, name: str,
          mode: str = "both", split_mode: str = "random", samples_per_epoch: int | None = None,
          init: Path | None = None, train_flights: int | None = None, modality_dropout: float = 0.0) -> Path:
    set_seed(seed)
    loaders, ds, split = make_loaders(dataset, batch_size=batch_size, seed=seed, split_mode=split_mode,
                                      samples_per_epoch=samples_per_epoch, train_flights=train_flights)
    if mode != "image" and "speed" not in ds.meta:
        raise ValueError(f"mode '{mode}' needs speed/RCS in the dataset (use dataset v2 or newer)")
    model = RadarCNN(n_classes=len(ds.class_names), mode=mode, modality_dropout=modality_dropout)
    if init:
        # Transfer learning: start from a model trained before (e.g. on simulated data)
        start = torch.load(init, map_location="cpu", weights_only=False)
        if start["class_names"] != ds.class_names:
            raise ValueError(f"class mismatch: {start['class_names']} vs {ds.class_names}")
        model.load_state_dict(start["model_state"])
        print(f"Initialised from {Path(init).name} (trained on {Path(start['dataset']).name})")
    if train_flights:
        print(f"Limited real data: {train_flights} training flight(s) per sub-class "
              f"-> {len(split['train'])} training segments")
    print(f"Mode: {mode}   Dataset: {Path(dataset).name}   Split: {split_mode}"
          + (f"   Balanced sampling: {samples_per_epoch} per epoch" if samples_per_epoch else ""))
    if modality_dropout:
        print(f"Modality dropout: {modality_dropout:.0%} of training samples lose the image or the features")
    print(f"Classes: {ds.class_names}")
    print(f"Train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])} images")
    print(f"Model: {count_parameters(model):,} parameters\n")

    n_classes = len(ds.class_names)
    loss_fn = nn.CrossEntropyLoss()
    # Validation loss with class weights: every class counts equally when choosing the best model
    val_counts = np.bincount(ds.labels[split["val"]], minlength=n_classes).astype(float)
    val_weights = torch.tensor(val_counts.sum() / (n_classes * np.maximum(val_counts, 1)), dtype=torch.float32)
    val_loss_fn = nn.CrossEntropyLoss(weight=val_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Lower the learning rate when validation loss stops improving (finer steps near the end)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / f"{name}.pt"
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_bal_acc": [], "lr": []}
    best_val, bad_epochs = float("inf"), 0
    t_start = time.perf_counter()

    print(f"{'epoch':>5} {'train loss':>11} {'train acc':>10} {'val loss':>9} {'val acc':>8} {'val bal':>8} "
          f"{'lr':>9} {'time':>6}")
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc, _ = run_epoch(model, loaders["train"], loss_fn, optimizer, n_classes)
        va_loss, va_acc, va_bal = run_epoch(model, loaders["val"], val_loss_fn, n_classes=n_classes)
        scheduler.step(va_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        for k, v in zip(history, [tr_loss, tr_acc, va_loss, va_acc, va_bal, lr_now]):
            history[k].append(v)

        improved = va_loss < best_val
        if improved:
            best_val, bad_epochs = va_loss, 0
            torch.save({
                "model_state": model.state_dict(),
                "class_names": ds.class_names,
                "mode": mode,
                "epoch": epoch,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "val_bal_acc": va_bal,
                "split_mode": split_mode,
                "train_flights": train_flights,
                "modality_dropout": modality_dropout,
                "init": str(init) if init else None,
                "dataset": str(dataset),
                "seed": seed,
            }, ckpt_path)
        else:
            bad_epochs += 1

        print(f"{epoch:>5} {tr_loss:>11.4f} {tr_acc:>9.1%} {va_loss:>9.4f} {va_acc:>7.1%} {va_bal:>7.1%} {lr_now:>9.1e} "
              f"{time.perf_counter() - t0:>5.0f}s {'  <- saved' if improved else ''}", flush=True)

        if bad_epochs >= patience:
            print(f"\nEarly stop: no improvement for {patience} epochs.")
            break

    best_epoch = int(np.argmin(history["val_loss"])) + 1
    print(f"\nBest model: epoch {best_epoch}, val loss {best_val:.4f}, "
          f"val acc {history['val_acc'][best_epoch - 1]:.1%}, val balanced acc {history['val_bal_acc'][best_epoch - 1]:.1%}")
    print(f"Total training time: {(time.perf_counter() - t_start) / 60:.1f} min")
    print(f"Saved model   : {ckpt_path}")

    with open(MODELS_DIR / f"{name}_history.json", "w") as f:
        json.dump(history, f, indent=1)
    plot_history(history, FIGURES_DIR / f"step2_training_{name}.png")
    print(f"Saved curves  : {FIGURES_DIR / f'step2_training_{name}.png'}")
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="Train RadarCNN")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=6, help="early stop after this many epochs without improvement")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=str, default="both", choices=["image", "features", "both"],
                        help="image = spectrogram only, features = speed + RCS only, both = combined")
    parser.add_argument("--split", type=str, default="random", choices=["random", "paper", "measurement"],
                        help="random (simulated), paper (split stored in the file), measurement (strict)")
    parser.add_argument("--samples-per-epoch", type=int, default=None,
                        help="class-balanced sampling with this many training samples per epoch")
    parser.add_argument("--init", type=str, default=None, help="start from this trained model (transfer learning)")
    parser.add_argument("--train-flights", type=int, default=None,
                        help="use only this many training measurements per sub-class (real data experiments)")
    parser.add_argument("--modality-dropout", type=float, default=0.0,
                        help="'both' mode: share of training samples that lose the image or the features (e.g. 0.4)")
    parser.add_argument("--name", type=str, default=None, help="name of the saved model (default: radar_<mode>_v2)")
    args = parser.parse_args()
    name = args.name or f"radar_{args.mode}_v2"
    train(Path(args.dataset), args.epochs, args.lr, args.batch_size, args.patience, args.seed, name, args.mode,
          args.split, args.samples_per_epoch, Path(args.init) if args.init else None, args.train_flights,
          args.modality_dropout)


if __name__ == "__main__":
    main()
