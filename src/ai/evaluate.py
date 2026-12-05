"""
Final exam: evaluate the trained model on the TEST split (600 images it has never seen,
not even during model selection).

Reports:
  1. Test accuracy + precision / recall / F1 per class
  2. Confusion matrix            : which target is mistaken for which
  3. Accuracy vs SNR             : how performance drops as the signal gets weaker
  4. Confidence analysis         : if the AI answers "unknown" when it is unsure (max probability
                                   below a threshold), how accurate are the answers it does give?
                                   A defence system should rather say "not sure" than be wrong.
  5. Gallery of mistakes         : the misclassified spectrograms, to understand why

Run from the project root:
    .venv\\Scripts\\python -m src.ai.evaluate
    .venv\\Scripts\\python -m src.ai.evaluate --model outputs/models/radar_cnn_v1.pt
    .venv\\Scripts\\python -m src.ai.evaluate --dataset data/processed/test_lowsnr.h5 --split all --physics

--physics : also apply the speed limits of src/ai/physics.py to the AI's answer (e.g. no fighter below 50 m/s)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.ai.data import DEFAULT_DATASET, make_loaders
from src.ai.model import RadarCNN
from src.ai.physics import apply_speed_limits, decode_speed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
SNR_BINS = [-5, 0, 5, 10, 15, 20]
# "Difficulty" variable used to break down the accuracy: SNR for simulated data,
# range for real data (no SNR is stored there; far targets give weaker echoes).
CONDITIONS = {
    "snr_db": {"label": "Raw per-pulse SNR [dB]  (weak -> strong)", "short": "SNR", "unit": "dB", "bins": SNR_BINS},
    "range_m": {"label": "Range [m]  (near -> far)", "short": "range", "unit": "m", "bins": [0, 25, 50, 75, 100, 200]},
}
CONFIDENCE_THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95]


@torch.no_grad()
def predict(model, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probabilities (N, n_classes), true labels (N,) and measured track features (N, 2) for a whole split."""
    model.eval()
    probs, labels, feats = [], [], []
    for x, f, y in loader:
        probs.append(torch.softmax(model(x, f), dim=1).numpy())
        labels.append(y.numpy())
        feats.append(f.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(feats)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_metrics(cm: np.ndarray) -> dict:
    """
    precision : of everything predicted as X, how much really was X  (few false alarms)
    recall    : of all real X, how many were found                   (few misses)
    f1        : balance of the two
    """
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1}


def plot_summary(cm, class_names, cond, cond_info, correct, y_true, conf_table, path, title_tag="simulated"):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    # 1. Confusion matrix (row-normalised %)
    ax = axes[0]
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{pct[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center", fontsize=10,
                    color="white" if pct[i, j] > 60 else "black")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted by AI")
    ax.set_ylabel("True target")
    ax.set_title("Confusion matrix (test set)")

    # 2. Accuracy vs SNR (or range), per class
    ax = axes[1]
    bins = cond_info["bins"]
    pos = np.arange(len(bins) - 1)
    width = 0.8 / len(class_names)
    for c, name in enumerate(class_names):
        accs = []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (y_true == c) & (cond >= a) & (cond < b)
            accs.append(correct[m].mean() * 100 if m.any() else np.nan)
        ax.bar(pos + (c - (len(class_names) - 1) / 2) * width, accs, width, label=name)
    overall = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (cond >= a) & (cond < b)
        overall.append(correct[m].mean() * 100 if m.any() else np.nan)
    ax.plot(pos, overall, "ko-", lw=2, label="all")
    ax.set_xticks(pos, [f"{a}..{b}" for a, b in zip(bins[:-1], bins[1:])])
    ax.set_xlabel(cond_info["label"])
    ax.set_ylabel("Accuracy [%]")
    ax.set_ylim(max(0, min(50, np.nanmin(overall) - 5)), 101)
    ax.set_title(f"Accuracy vs {cond_info['short']}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="y")

    # 3. Confidence threshold: answered fraction vs accuracy of the answers
    ax = axes[2]
    th = [r["threshold"] for r in conf_table]
    ax.plot(th, [r["answered"] * 100 for r in conf_table], "o-", label="answered (not 'unknown')")
    ax.plot(th, [r["accuracy_answered"] * 100 for r in conf_table], "s-", label="accuracy of answers")
    for r in conf_table:
        ax.annotate(f"{r['accuracy_answered']:.1%}", (r["threshold"], r["accuracy_answered"] * 100),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xlabel("Confidence threshold (below -> 'unknown')")
    ax.set_ylabel("%")
    ax.set_title("Saying 'unknown' when unsure")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3)

    fig.suptitle(f"AI evaluation on unseen test data ({title_tag})", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_mistakes(images, y_true, y_pred, probs, cond, cond_info, class_names, path, max_n=16):
    wrong = np.flatnonzero(y_true != y_pred)
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-probs[wrong].max(axis=1))][:max_n]   # most confident mistakes first
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(images[i], aspect="auto", origin="lower", cmap="jet", vmin=0, vmax=255)
        ax.set_title(f"true: {class_names[y_true[i]]}\nAI: {class_names[y_pred[i]]} ({probs[i].max():.0%})"
                     f"  {cond_info['short']} {cond[i]:.0f} {cond_info['unit']}", fontsize=9)
    fig.suptitle("Mistakes on the test set (most confident first)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=100)
    plt.close(fig)


def evaluate(model_path: Path, dataset: Path | None = None, split_override: str | None = None,
             physics: bool = False) -> dict:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    mode = ckpt.get("mode", "image")                  # version-1 models were image-only
    model = RadarCNN(n_classes=len(class_names), mode=mode)
    model.load_state_dict(ckpt["model_state"])
    dataset = Path(dataset) if dataset else Path(ckpt["dataset"])   # the dataset the model was trained on

    # Same seed as training -> exactly the same test split, never used for training or model selection
    split_mode = split_override or ckpt.get("split_mode", "random")
    loaders, ds, split = make_loaders(dataset, seed=ckpt.get("seed", 42), split_mode=split_mode)
    test_idx = split["test"]
    probs, y_true, feats = predict(model, loaders["test"])
    if physics:
        if "speed" not in ds.meta:
            raise ValueError("--physics needs track speed in the dataset (simulated dataset v2 or newer)")
        probs = apply_speed_limits(probs, decode_speed(feats), class_names)
    y_pred = probs.argmax(axis=1)
    correct = y_pred == y_true
    cond_key = "snr_db" if "snr_db" in ds.meta else "range_m"
    cond_info = CONDITIONS[cond_key]
    cond = ds.meta[cond_key][test_idx]
    bins = cond_info["bins"]
    n = len(class_names)

    cm = confusion_matrix(y_true, y_pred, n)
    pcm = per_class_metrics(cm)
    balanced_acc = float(np.mean(pcm["recall"]))
    max_prob = probs.max(axis=1)
    conf_table = []
    for t in CONFIDENCE_THRESHOLDS:
        answered = max_prob >= t
        conf_table.append({
            "threshold": t,
            "answered": float(answered.mean()),
            "accuracy_answered": float(correct[answered].mean()) if answered.any() else float("nan"),
        })

    # ---- Print report ----
    name = model_path.stem
    if dataset.resolve() != Path(ckpt["dataset"]).resolve():
        name += f"_on_{dataset.stem}"            # tested on another dataset: do not overwrite the normal results
    if physics:
        name += "+physics"
    print(f"Model   : {model_path.name} (mode '{mode}', epoch {ckpt['epoch']}, val acc {ckpt['val_acc']:.1%})"
          + ("   + physics speed limits" if physics else ""))
    print(f"Dataset : {dataset.name}   Split: {split_mode}")
    print(f"Test set: {len(y_true)} unseen images\n")
    print(f"TEST ACCURACY: {correct.mean():.1%}  ({correct.sum()}/{len(correct)} correct)")
    print(f"BALANCED ACCURACY (every class counts equally): {balanced_acc:.1%}\n")
    print(f"{'class':<12}{'precision':>10}{'recall':>8}{'f1':>7}")
    for c, cname in enumerate(class_names):
        print(f"{cname:<12}{pcm['precision'][c]:>10.1%}{pcm['recall'][c]:>8.1%}{pcm['f1'][c]:>7.3f}")
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(" " * 12 + "".join(f"{c:>12}" for c in class_names))
    for c, cname in enumerate(class_names):
        print(f"{cname:<12}" + "".join(f"{v:>12}" for v in cm[c]))
    print(f"\nAccuracy vs {cond_info['short']}:")
    for a, b in zip(bins[:-1], bins[1:]):
        m = (cond >= a) & (cond < b)
        if m.any():
            print(f"  {a:>3}..{b:<3} {cond_info['unit']:<2} : {correct[m].mean():6.1%}  ({m.sum()} images)")
    print("\nIf the AI says 'unknown' below a confidence threshold:")
    for r in conf_table:
        print(f"  threshold {r['threshold']:.2f}: answers {r['answered']:6.1%} of targets, "
              f"accuracy of those answers {r['accuracy_answered']:6.1%}")

    # ---- Figures and JSON ----
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tag = "simulated" if cond_key == "snr_db" else f"real radar, {split_mode} split"
    plot_summary(cm, class_names, cond, cond_info, correct, y_true, conf_table,
                 FIGURES_DIR / f"step2_evaluation_{name}.png", title_tag=tag)
    plot_mistakes(ds.images[test_idx], y_true, y_pred, probs, cond, cond_info, class_names,
                  FIGURES_DIR / f"step2_mistakes_{name}.png")

    metrics = {
        "model": name,
        "physics": physics,
        "mode": mode,
        "dataset": dataset.name,
        "split_mode": split_mode,
        "test_accuracy": float(correct.mean()),
        "balanced_accuracy": balanced_acc,
        "n_test": int(len(y_true)),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class": {cname: {k: float(v[c]) for k, v in pcm.items()} for c, cname in enumerate(class_names)},
        "condition": cond_key,
        "condition_label": cond_info["label"],
        "accuracy_vs_condition": {f"{a}..{b}": float(correct[(cond >= a) & (cond < b)].mean())
                                  for a, b in zip(bins[:-1], bins[1:]) if np.any((cond >= a) & (cond < b))},
        "confidence": conf_table,
    }
    out_json = model_path.with_name(f"{name}_test_metrics.json")
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"\nSaved: {FIGURES_DIR / f'step2_evaluation_{name}.png'}")
    print(f"       {FIGURES_DIR / f'step2_mistakes_{name}.png'}")
    print(f"       {out_json}")
    return metrics


def plot_comparison(results: list[dict], path: Path) -> None:
    """Side-by-side comparison of several evaluated models."""
    labels = [f"{r['model'].removesuffix('.pt')}\n({r['mode']})" for r in results]
    class_names = results[0]["class_names"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    ax = axes[0]
    acc = [r["test_accuracy"] * 100 for r in results]
    bars = ax.bar(range(len(results)), acc, color=plt.cm.tab10(np.arange(len(results))))
    for b, a in zip(bars, acc):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.5, f"{a:.1f}%", ha="center", fontweight="bold")
    ax.set_xticks(range(len(results)), labels, fontsize=8)
    ax.set_ylim(min(50, min(acc) - 5), 102)
    ax.set_ylabel("Test accuracy [%]")
    ax.set_title("Overall test accuracy")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    for k, r in enumerate(results):
        bins = list(r["accuracy_vs_condition"])
        ax.plot(range(len(bins)), [r["accuracy_vs_condition"][b] * 100 for b in bins], "o-", lw=2,
                color=plt.cm.tab10(k), label=labels[k].replace("\n", " "))
    ax.set_xticks(range(len(bins)), bins)
    ax.set_xlabel(results[0].get("condition_label", "SNR [dB]"))
    ax.set_ylabel("Accuracy [%]")
    ax.set_title("Accuracy vs signal strength")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    width = 0.8 / len(results)
    for k, r in enumerate(results):
        rec = [r["per_class"][c]["recall"] * 100 for c in class_names]
        ax.bar(np.arange(len(class_names)) + (k - (len(results) - 1) / 2) * width, rec, width,
               color=plt.cm.tab10(k), label=labels[k].replace("\n", " "))
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_ylim(min(50, min(r["per_class"][c]["recall"] * 100 for r in results for c in class_names) - 5), 102)
    ax.set_ylabel("Recall [%] (targets of this type correctly found)")
    ax.set_title("Per-class recall")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Model comparison on unseen test data", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main():
    parser = argparse.ArgumentParser(description="Evaluate RadarCNN on the test split")
    parser.add_argument("--model", type=str, nargs="+", default=["outputs/models/radar_both_v2.pt"],
                        help="one model, or several to compare")
    parser.add_argument("--dataset", type=str, default=None,
                        help="default: the dataset each model was trained on")
    parser.add_argument("--split", type=str, default=None, choices=["random", "paper", "measurement", "all"],
                        help="default: the split each model was trained with; 'all' = whole file is test data")
    parser.add_argument("--physics", action="store_true",
                        help="also evaluate every model with the physics speed limits (src/ai/physics.py)")
    parser.add_argument("--figure", type=str, default="step2_model_comparison.png",
                        help="file name of the comparison figure")
    args = parser.parse_args()

    results = []
    for m in args.model:
        for phys in ([False, True] if args.physics else [False]):
            results.append(evaluate(resolve(m), resolve(args.dataset) if args.dataset else None, args.split, phys))
            print("\n" + "=" * 80 + "\n")
    if len(results) > 1:
        out = FIGURES_DIR / args.figure
        plot_comparison(results, out)
        print(f"{'model':<44}{'mode':<10}{'test acc':>9}{'balanced':>10}")
        for r in results:
            print(f"{r['model']:<44}{r['mode']:<10}{r['test_accuracy']:>9.1%}{r['balanced_accuracy']:>10.1%}")
        print(f"\nComparison figure: {out}")


if __name__ == "__main__":
    main()
