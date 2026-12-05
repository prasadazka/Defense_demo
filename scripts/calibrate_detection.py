"""
Calibrate the "is there really a target?" decision of the dashboard WITHOUT using the truth.

CFAR at pfa = 1e-6 on a 6000 x 150 range-Doppler map still gives about one false cell per
map, so "any CFAR cell" is not a usable detection rule. This script measures, for empty
scenes (noise + clutter only) and for real targets, a few statistics of the strongest
range cell, so that a threshold can be chosen with a known false-alarm rate.

    .venv\\Scripts\\python -m scripts.calibrate_detection --n 60 --empty 240 > outputs/detection_calibration.log
"""

import argparse
from pathlib import Path

import numpy as np

from src.dataset.generate import MAX_CELL_ERROR
from src.processing.processing import target_contrast_db, process
from src.simulator.radar_config import SPEED_OF_LIGHT
from src.simulator.simulator import RadarSimulator
from src.simulator.targets import TARGET_CLASSES, random_target

NOTCH_HZ = 300.0


def cell_stats(res) -> tuple[int, float]:
    """(number of CFAR cells outside the notch, target contrast in dB) of the chosen range cell."""
    if res.target_cell is None:
        return 0, 0.0
    keep = np.abs(res.doppler_axis) >= NOTCH_HZ
    n_det = int(res.detections[keep, res.target_cell].sum())
    return n_det, target_contrast_db(res.rd_power, res.doppler_axis, res.target_cell, NOTCH_HZ)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80, help="scans per (class, SNR) group")
    ap.add_argument("--empty", type=int, default=240, help="scans of empty scenes")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="outputs/detection_calibration.npz")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    sim = RadarSimulator(rng=rng)
    dr = SPEED_OF_LIGHT / (2 * sim.cfg.sample_rate)
    groups = [("empty", None)] + [(c, s) for c in TARGET_CLASSES for s in (-5.0, 0.0, 5.0)]
    rows = []                                   # group index, n_det, peak_db, on_target
    for g, (name, snr) in enumerate(groups):
        for _ in range(args.empty if name == "empty" else args.n):
            cnr = rng.uniform(20, 45)
            tgt = random_target(name if name != "empty" else "fighter", rng)
            data = sim.simulate(tgt, snr_db=-300.0 if name == "empty" else snr, cnr_db=cnr,
                                clutter_spread=rng.uniform(0.1, 1.0))
            res = process(data)
            n_det, peak = cell_stats(res)
            mid = tgt.range0 + tgt.radial_velocity * sim.cfg.dwell_time / 2
            true_cell = int(round((mid - data.window_start) / dr))
            on = name != "empty" and res.target_cell is not None and abs(res.target_cell - true_cell) <= MAX_CELL_ERROR
            rows.append((g, n_det, peak, on))
        r = np.array([x for x in rows if x[0] == g], dtype=float)
        print(f"{name:<11} snr={snr!s:>5}  any-CFAR={np.mean(r[:, 1] > 0):5.1%}  on-target={np.mean(r[:, 3]):5.1%}  "
              f"n_det median={np.median(r[:, 1]):5.0f}  contrast median={np.median(r[:, 2]):5.1f} dB  max={r[:, 2].max():5.1f} dB", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, rows=np.array(rows, dtype=float), groups=np.array([f"{n}|{s}" for n, s in groups]))
    print("saved", args.out)


if __name__ == "__main__":
    main()
