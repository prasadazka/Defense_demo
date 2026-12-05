"""
Dataset generator: creates thousands of labelled micro-Doppler images for AI training.

For every sample:
  1. pick a random target of the class (random size, speed, angle, blades...)
  2. pick random conditions (SNR, clutter strength, clutter spread, position in the window)
  3. simulate raw I/Q -> run the full processing chain (the processing does NOT know the label)
  4. if CFAR detected the target: convert its spectrogram into a fixed-size image (128 x 128)

Images are saved with their labels and metadata in one HDF5 file.

Run from the project root:
    .venv\\Scripts\\python -m src.dataset.generate --per-class 1000
    .venv\\Scripts\\python -m src.dataset.generate --per-class 20 --out data/processed/test.h5   (quick test)
    .venv\\Scripts\\python -m src.dataset.generate --per-class 500 --snr -5 0 --seed 2026 --out data/processed/test_lowsnr.h5
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

from src.processing.processing import process, to_db
from src.simulator.radar_config import SPEED_OF_LIGHT, RadarConfig
from src.simulator.simulator import RadarSimulator
from src.simulator.targets import TARGET_CLASSES, random_target

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SIZE = (128, 128)          # (Doppler bins, time frames)
DYNAMIC_RANGE_DB = 40.0

# Random conditions for every sample (wide ranges -> the AI must not depend on one setting)
SNR_RANGE_DB = (-5.0, 20.0)      # raw per-pulse SNR of the target body
CNR_RANGE_DB = (20.0, 45.0)      # clutter strength
CLUTTER_SPREAD = (0.1, 1.0)      # m/s, how much the ground clutter fluctuates
MAX_CELL_ERROR = 3               # CFAR cell further than this from the truth = wrong detection


def spectrogram_to_image(spec: np.ndarray, size=IMAGE_SIZE, dyn_range=DYNAMIC_RANGE_DB) -> np.ndarray:
    """
    Spectrogram power -> uint8 image (0..255).
    dB scale, normalised to its own peak, clipped to dyn_range dB, resized to a fixed size.
    """
    s = to_db(spec)
    s = np.clip(s - s.max(), -dyn_range, 0) / dyn_range + 1.0          # 0..1
    zoom = (size[0] / s.shape[0], size[1] / s.shape[1])
    s = ndimage.zoom(s, zoom, order=1)
    return np.round(np.clip(s, 0, 1) * 255).astype(np.uint8)


def generate_chunk(class_name: str, n_wanted: int, seed: int, snr_range=SNR_RANGE_DB) -> dict:
    """Generate n_wanted detected samples of one class. Runs in a worker process."""
    rng = np.random.default_rng(seed)
    cfg = RadarConfig()
    sim = RadarSimulator(cfg, rng=rng)
    dr = SPEED_OF_LIGHT / (2 * cfg.sample_rate)

    out = {k: [] for k in ["images", "snr_db", "cnr_db", "range_m", "radial_velocity", "aspect_deg", "cell_error",
                           "speed", "rcs"]}
    attempts = misses = 0
    while len(out["images"]) < n_wanted and attempts < 3 * n_wanted:
        attempts += 1
        tgt = random_target(class_name, rng)
        snr = rng.uniform(*snr_range)
        cnr = rng.uniform(*CNR_RANGE_DB)
        data = sim.simulate(tgt, snr_db=snr, cnr_db=cnr, clutter_spread=rng.uniform(*CLUTTER_SPREAD))
        res = process(data)

        # True cell at mid-dwell (a fast jet moves several cells during the 0.2 s dwell)
        mid_range = tgt.range0 + tgt.radial_velocity * cfg.dwell_time / 2
        true_cell = int(round((mid_range - data.window_start) / dr))
        if res.target_cell is None or abs(res.target_cell - true_cell) > MAX_CELL_ERROR:
            misses += 1          # not detected, or CFAR locked onto something else
            continue

        out["images"].append(spectrogram_to_image(res.spectrogram))
        out["snr_db"].append(snr)
        out["cnr_db"].append(cnr)
        out["range_m"].append(tgt.range0)
        out["radial_velocity"].append(tgt.radial_velocity)
        out["aspect_deg"].append(np.rad2deg(tgt.aspect))
        out["cell_error"].append(res.target_cell - true_cell)
        out["speed"].append(tgt.speed)           # true values; measurement errors are added at training time
        out["rcs"].append(tgt.total_rcs)

    out["class_name"] = class_name
    out["attempts"] = attempts
    out["misses"] = misses
    return out


def generate_dataset(per_class: int, out_path: Path, workers: int, seed: int, chunk_size: int = 25,
                     snr_range=SNR_RANGE_DB) -> None:
    class_names = list(TARGET_CLASSES)
    seeds = np.random.SeedSequence(seed)

    # Split the work into small chunks so all CPU cores stay busy
    tasks = []
    for name in class_names:
        remaining = per_class
        while remaining > 0:
            n = min(chunk_size, remaining)
            tasks.append((name, n, int(seeds.spawn(1)[0].generate_state(1)[0]), snr_range))
            remaining -= n

    print(f"Generating {per_class} samples x {len(class_names)} classes = {per_class * len(class_names)} "
          f"samples, {len(tasks)} chunks, {workers} workers")
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(generate_chunk, *task) for task in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                elapsed = time.perf_counter() - t0
                print(f"  {i}/{len(tasks)} chunks done  ({elapsed:5.0f} s elapsed, "
                      f"~{elapsed / i * (len(tasks) - i):5.0f} s left)", flush=True)

    # Merge chunks (sorted by class so the file is easy to inspect)
    results.sort(key=lambda r: class_names.index(r["class_name"]))
    images = np.stack([img for r in results for img in r["images"]])
    labels = np.array([class_names.index(r["class_name"]) for r in results for _ in r["images"]], dtype=np.int8)
    meta = {k: np.array([v for r in results for v in r[k]], dtype=np.float32)
            for k in ["snr_db", "cnr_db", "range_m", "radial_velocity", "aspect_deg", "cell_error", "speed", "rcs"]}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("images", data=images, compression="gzip", compression_opts=4)
        f.create_dataset("labels", data=labels)
        for k, v in meta.items():
            f.create_dataset(k, data=v)
        f.attrs["class_names"] = class_names
        f.attrs["image_size"] = IMAGE_SIZE
        f.attrs["dynamic_range_db"] = DYNAMIC_RANGE_DB
        f.attrs["snr_range_db"] = snr_range
        f.attrs["cnr_range_db"] = CNR_RANGE_DB
        f.attrs["seed"] = seed
        f.attrs["radar_config"] = RadarConfig().summary()

    print(f"\nSaved {len(images)} images {images.shape} to {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Total time: {time.perf_counter() - t0:.0f} s\n")
    print(f"{'class':<12}{'samples':>8}{'attempts':>10}{'missed':>8}{'miss rate':>11}")
    for name in class_names:
        rs = [r for r in results if r["class_name"] == name]
        n = sum(len(r["images"]) for r in rs)
        att = sum(r["attempts"] for r in rs)
        miss = sum(r["misses"] for r in rs)
        print(f"{name:<12}{n:>8}{att:>10}{miss:>8}{miss / att:>10.1%}")


def main():
    parser = argparse.ArgumentParser(description="Generate the simulated micro-Doppler dataset")
    parser.add_argument("--per-class", type=int, default=1000, help="samples per target class")
    parser.add_argument("--out", type=str, default="data/processed/dataset_v2.h5")
    parser.add_argument("--workers", type=int, default=4, help="parallel processes (CPU cores)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snr", type=float, nargs=2, default=SNR_RANGE_DB, metavar=("MIN", "MAX"),
                        help="SNR range in dB (e.g. --snr -5 0 for a hard low-SNR test set)")
    args = parser.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    generate_dataset(args.per_class, out, args.workers, args.seed, snr_range=tuple(args.snr))


if __name__ == "__main__":
    main()
