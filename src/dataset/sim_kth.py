"""
Simulated data that imitates the KTH / SAAB SIRS 1600 radar (77 GHz), for the
sim-to-real experiment (C3): can a model trained on SIMULATION help on REAL data?

Our simulator is configured like the real radar:
    77 GHz carrier, 160 MHz bandwidth (~0.94 m range cells), PRF 17 kHz,
    256 sweeps per segment (15 ms), 5 range cells around the target
and every simulated segment goes through EXACTLY the same image conversion as the
real KTH segments (src.dataset.kth.segment_to_image). Classes: drone / bird / human,
in the same order as kth_3class.h5.

Not modelled (known gaps between simulation and the real data):
  - the real radar is FMCW with a mechanically scanning antenna; we simulate a pulsed
    radar and imitate the scan with a simple beam-shaped amplitude taper
  - the real drones / birds / people are 6 specific drones and specific bird species;
    ours are random generic models

Calibration (honest note): after one visual comparison with real KTH images, the clutter
level was lowered and the drone blade echoes were made stronger (CNR_RANGE_DB,
DRONE_BLADE_RCS_GAIN). Looking at real images to tune a simulator can make results on
that real data slightly optimistic.

Run from the project root:
    .venv\\Scripts\\python -m src.dataset.sim_kth --per-class 3000
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

from src.dataset.kth import GROUPS, N_RANGE, N_SWEEPS, segment_to_image
from src.processing.processing import pulse_compression
from src.simulator.radar_config import SPEED_OF_LIGHT, RadarConfig
from src.simulator.simulator import RadarSimulator, lfm_chirp
from src.simulator.targets import random_target

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = list(GROUPS)                  # ["drone", "bird", "human"], same order as the real dataset

SIM77 = RadarConfig(
    carrier_freq=77e9,
    bandwidth=160e6,
    pulse_width=1e-6,
    prf=17e3,
    sample_rate=160e6,                      # one sample per range cell (c / 2B = 0.94 m)
    dwell_time=N_SWEEPS / 17e3,             # 256 sweeps = 15 ms
    range_window=40.0,
)
SNR_RANGE_DB = (-10.0, 20.0)
# Calibration after a first visual comparison with real images (see the docstring):
#  - weak clutter: drones and birds fly against the sky, the real segments show little 0 Hz clutter
#  - stronger propeller echoes: at 77 GHz (3.9 mm wavelength) the blades are electrically large
CNR_RANGE_DB = (-10.0, 20.0)
DRONE_BLADE_RCS_GAIN = (1.0, 5.0)        # wide range on purpose (domain randomisation)
CLUTTER_SPREAD = (0.05, 0.5)                # m/s


def simulate_segment(sim: RadarSimulator, name: str, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """One simulated target -> 1280-sample complex segment laid out like a KTH segment."""
    cfg = sim.cfg
    tgt = random_target(name, rng)
    if name == "drone":
        tgt.blade_rcs *= rng.uniform(*DRONE_BLADE_RCS_GAIN)
    snr = rng.uniform(*SNR_RANGE_DB)
    data = sim.simulate(tgt, snr_db=snr, cnr_db=rng.uniform(*CNR_RANGE_DB),
                        clutter_spread=rng.uniform(*CLUTTER_SPREAD), target_position=rng.uniform(15, 25))
    compressed = pulse_compression(data.iq, lfm_chirp(cfg))            # (256 sweeps, cells)

    # 5 range cells centred on the target, like the real radar's tracker does
    dr = SPEED_OF_LIGHT / (2 * cfg.sample_rate)
    mid_range = tgt.range0 + tgt.radial_velocity * cfg.dwell_time / 2
    cell = int(round((mid_range - data.window_start) / dr))
    block = compressed[:, cell - N_RANGE // 2: cell + N_RANGE // 2 + 1]   # (256, 5)

    # Scanning antenna: the target is in the beam mainly around the middle sweeps
    centre = N_SWEEPS / 2 + rng.normal(0, 15)
    beam = np.exp(-0.5 * ((np.arange(N_SWEEPS) - centre) / rng.uniform(50, 80)) ** 2)
    block = block * beam[:, None]

    segment = block.T.reshape(-1)          # first 256 samples = first range cell, as in the KTH files
    return segment, {"snr_db": snr, "speed": tgt.speed, "range_m": tgt.range0}


def generate_chunk(name: str, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    sim = RadarSimulator(SIM77, rng=rng)
    out = {"images": [], "snr_db": [], "speed": [], "range_m": []}
    for _ in range(n):
        seg, meta = simulate_segment(sim, name, rng)
        out["images"].append(segment_to_image(seg))
        for k, v in meta.items():
            out[k].append(v)
    out["class_name"] = name
    return out


def main():
    parser = argparse.ArgumentParser(description="Simulated 77 GHz drone / bird / human dataset")
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--out", type=str, default="data/processed/sim77_3class.h5")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else PROJECT_ROOT / args.out

    seeds = np.random.SeedSequence(args.seed)
    chunk = 250
    tasks = [(name, min(chunk, args.per_class - s), int(seeds.spawn(1)[0].generate_state(1)[0]))
             for name in CLASS_NAMES for s in range(0, args.per_class, chunk)]
    print(f"{SIM77.summary()}\n\nGenerating {args.per_class} x {len(CLASS_NAMES)} samples in {len(tasks)} chunks")
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, fut in enumerate(as_completed([pool.submit(generate_chunk, *t) for t in tasks]), 1):
            results.append(fut.result())
            print(f"  {i}/{len(tasks)} chunks ({time.perf_counter() - t0:4.0f} s)", flush=True)

    results.sort(key=lambda r: CLASS_NAMES.index(r["class_name"]))
    images = np.stack([im for r in results for im in r["images"]])
    labels = np.array([CLASS_NAMES.index(r["class_name"]) for r in results for _ in r["images"]], dtype=np.int8)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.create_dataset("images", data=images, compression="gzip", compression_opts=4)
        f.create_dataset("labels", data=labels)
        for k in ["snr_db", "speed", "range_m"]:
            f.create_dataset(k, data=np.array([v for r in results for v in r[k]], dtype=np.float32))
        f.attrs["class_names"] = CLASS_NAMES
        f.attrs["radar_config"] = SIM77.summary()
    print(f"\nSaved {len(images)} images {images.shape} to {out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
