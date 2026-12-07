"""
Collect calibration data through the dashboard scan path (dashboard.server.Engine.scan).

The offline datasets keep only scans where CFAR locked on the target; the dashboard instead
accepts a detection when it stands 18 dB above the background, with up to 4 looks. The AI's
confidence must be honest for THESE scans, so we record them directly:

    true class, detected, on_target, raw AI scores (logits), measured track speed,
    detection strength (dB above background), SNR setting, clutter setting

Seed 4242 (the end-to-end check scripts/evaluate_dashboard.py uses 2027, so the two never share scans).

    .venv\\Scripts\\python -m scripts.calib_dashboard --n 200
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from dashboard.server import DEFAULT_MODEL, Engine
from src.ai.physics import decode_speed
from src.simulator.targets import TARGET_CLASSES

OUT = Path(__file__).resolve().parents[1] / "outputs" / "calib_dashboard.npz"


class Recorder(torch.nn.Module):
    """Wraps the AI model and keeps the raw scores and track features of the last call."""

    def __init__(self, model):
        super().__init__()
        self.model, self.last = model, None

    def forward(self, x, f):
        z = self.model(x, f)
        self.last = (z.numpy()[0].copy(), float(decode_speed(f.numpy())[0]))
        return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--n", type=int, default=200, help="scans per target type")
    ap.add_argument("--snr", type=float, nargs=2, default=[-5.0, 5.0])
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    engine = Engine(Path(args.model))
    engine.model = Recorder(engine.model)
    rng = np.random.default_rng(args.seed)
    names = list(engine.class_names)
    rows = {k: [] for k in ("true", "detected", "on_target", "logits", "speed", "contrast_db", "snr_db", "clutter")}
    t0 = time.perf_counter()
    for name in TARGET_CLASSES:
        for i in range(args.n):
            snr, clutter = float(rng.uniform(*args.snr)), float(rng.integers(0, 11))
            engine.model.last = None
            r = engine.scan(name, snr, clutter, seed=int(rng.integers(0, 2**31)))
            z, v = engine.model.last if r["detected"] else (np.full(len(names), np.nan), np.nan)
            rows["true"].append(names.index(name))
            rows["detected"].append(r["detected"])
            rows["on_target"].append(bool(r.get("on_target", False)))
            rows["logits"].append(z)
            rows["speed"].append(v)
            rows["contrast_db"].append(r["report"].get("contrast_db", np.nan))
            rows["snr_db"].append(snr)
            rows["clutter"].append(clutter)
        print(f"{name}: done ({time.perf_counter() - t0:.0f} s)", flush=True)
    np.savez(args.out, class_names=np.array(names), **{k: np.array(v) for k, v in rows.items()})
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
