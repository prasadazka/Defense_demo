"""
Confidence calibration by temperature scaling.

Problem: at weak signal the AI sometimes gives a WRONG answer with ~100 % confidence.
A confidence of 90 % should mean "right about 9 times out of 10"; it did not.

Fix (Guo et al. 2017, "On Calibration of Modern Neural Networks"): divide the network's
raw scores (logits) by one number T before the softmax:

    probabilities = softmax(logits / T)

T > 1 makes the AI less sure, T < 1 more sure. The ANSWER (the largest score) never changes,
so accuracy stays exactly the same; only the confidence becomes honest, and more doubtful
cases fall below the dashboard's NOT SURE line (70 %).

T is fitted on data the model never trained on, and is checked on two OTHER test sets:
  fit   : dataset_v2 validation split (all signal levels)
          + calib_lowsnr.h5 (new low-signal data, -5..5 dB, seed 777)
  check : dataset_v2 test split, test_lowsnr.h5 (-5..0 dB, seed 2026) - never used for fitting

The physics speed check runs after the temperature, exactly as on the dashboard, and T is
chosen to give the best (lowest) log-loss of those final probabilities.

    .venv\\Scripts\\python -m src.ai.calibrate
    .venv\\Scripts\\python -m src.ai.calibrate --save outputs/models/abhijna_v1_cal.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.ai.data import PROJECT_ROOT, SpectrogramDataset, load_h5, make_loaders
from src.ai.model import RadarCNN
from src.ai.physics import apply_speed_limits, decode_speed

MODELS = PROJECT_ROOT / "outputs" / "models"
DATA = PROJECT_ROOT / "data" / "processed"
UNSURE_BELOW = 0.70                      # the dashboard's NOT SURE line
T_GRID = np.exp(np.linspace(np.log(0.5), np.log(20.0), 400))


def load_model(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = RadarCNN(n_classes=len(ckpt["class_names"]), mode=ckpt["mode"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def logits_of(model, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw scores (N, C), true labels (N,) and measured track speed (N,) for a whole loader."""
    z, y, v = [], [], []
    for x, f, lab in loader:
        z.append(model(x, f).numpy())
        y.append(lab.numpy())
        v.append(decode_speed(f.numpy()))
    return np.concatenate(z).astype(np.float64), np.concatenate(y), np.concatenate(v)


def whole_file(path: Path, seed: int):
    """Every sample of a separate file, with one fixed tracker error per sample (as for a test split)."""
    ds = load_h5(path)
    d = SpectrogramDataset(ds.images, ds.labels, ds.meta["speed"], ds.meta["rcs"], augment=False, seed=seed)
    return DataLoader(d, batch_size=128, shuffle=False), ds


def final_probs(z: np.ndarray, speed: np.ndarray, T: float, class_names) -> np.ndarray:
    """Dashboard order: softmax(logits / T), then the physics speed check."""
    s = z / T
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=1, keepdims=True)
    return apply_speed_limits(p, speed, class_names)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: average gap between confidence and accuracy (0 = honest)."""
    conf, correct = p.max(axis=1), p.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    ok, sure = pred == y, conf >= UNSURE_BELOW
    return {
        "n": int(len(y)),
        "accuracy": float(ok.mean()),
        "ece": ece(p, y),
        "log_loss": nll(p, y),
        "wrong_total": int((~ok).sum()),
        "wrong_ge90": int((~ok & (conf >= 0.9)).sum()),
        "wrong_answered": int((~ok & sure).sum()),          # wrong AND shown as an answer (not NOT SURE)
        "not_sure": int((~sure).sum()),
        "correct_but_not_sure": int((ok & ~sure).sum()),
        "accuracy_when_answered": float(ok[sure].mean()) if sure.any() else float("nan"),
        "mean_conf_when_wrong": float(conf[~ok].mean()) if (~ok).any() else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "abhijna_v1.pt"))
    ap.add_argument("--calib", default=str(DATA / "calib_lowsnr.h5"))
    ap.add_argument("--lowsnr-test", default=str(DATA / "test_lowsnr.h5"))
    ap.add_argument("--save", default="", help="write a copy of the model with the fitted temperature")
    args = ap.parse_args()

    model, ckpt = load_model(Path(args.model))
    names = ckpt["class_names"]
    loaders, _, _ = make_loaders(Path(ckpt["dataset"]), seed=ckpt.get("seed", 42), split_mode=ckpt.get("split_mode", "random"))
    calib_loader, calib_ds = whole_file(Path(args.calib), seed=777)
    low_loader, _ = whole_file(Path(args.lowsnr_test), seed=2026)

    zv, yv, vv = logits_of(model, loaders["val"])
    zc, yc, vc = logits_of(model, calib_loader)
    z_fit, y_fit, v_fit = np.concatenate([zv, zc]), np.concatenate([yv, yc]), np.concatenate([vv, vc])
    print(f"fit set: {len(yv)} validation + {len(yc)} new low-signal samples "
          f"(SNR {calib_ds.meta['snr_db'].min():.1f}..{calib_ds.meta['snr_db'].max():.1f} dB)")

    losses = np.array([nll(final_probs(z_fit, v_fit, t, names), y_fit) for t in T_GRID])
    T = float(T_GRID[losses.argmin()])
    print(f"fitted temperature T = {T:.2f}  (log-loss {nll(final_probs(z_fit, v_fit, 1.0, names), y_fit):.4f} at T=1 "
          f"-> {losses.min():.4f})\n")

    tests = {"fit set (val + calib)": (z_fit, y_fit, v_fit), "test split (all SNR)": logits_of(model, loaders["test"]),
             "test_lowsnr (-5..0 dB)": logits_of(model, low_loader)}
    keys = ["n", "accuracy", "ece", "log_loss", "wrong_total", "wrong_ge90", "wrong_answered", "not_sure",
            "correct_but_not_sure", "accuracy_when_answered", "mean_conf_when_wrong"]
    report = {"temperature": T, "unsure_below": UNSURE_BELOW, "sets": {}}
    for name, (z, y, v) in tests.items():
        before, after = summary(final_probs(z, v, 1.0, names), y), summary(final_probs(z, v, T, names), y)
        report["sets"][name] = {"before": before, "after": after}
        print(f"== {name}")
        for k in keys:
            fmt = (lambda x: f"{x:.3f}") if isinstance(before[k], float) else str
            print(f"   {k:<24}{fmt(before[k]):>10}  ->  {fmt(after[k]):>10}")
        print()

    out = PROJECT_ROOT / "outputs" / "calibration_v1.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"saved {out.relative_to(PROJECT_ROOT)}")
    if args.save:
        ckpt["temperature"] = T
        ckpt["calibration"] = {"method": "temperature scaling, fitted after the physics check",
                               "fit": ["dataset_v2 val split", Path(args.calib).name], "report": out.name}
        torch.save(ckpt, args.save)
        print(f"saved calibrated model {args.save}")


if __name__ == "__main__":
    main()
