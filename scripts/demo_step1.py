"""
Step 1 demo: simulate the 4 targets, run the processing chain, and plot every stage.

Run from the project root:
    .venv\\Scripts\\python -m scripts.demo_step1
    .venv\\Scripts\\python -m scripts.demo_step1 --seed 7 --snr -5

Saves into outputs/figures/:
    step1_pipeline.png      raw -> clean -> range-Doppler -> spectrogram, for each target
    step1_fingerprints.png  the 4 micro-Doppler fingerprints side by side (for presentations)
    step1_variety.png       several random examples per target (what the AI will learn from)
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.processing.processing import micro_doppler_spectrogram, process, to_db
from src.simulator.simulator import RadarSimulator
from src.simulator.targets import TARGET_CLASSES, random_target

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"
TITLES = {"fighter": "Fighter jet", "helicopter": "Helicopter", "drone": "Quadcopter drone", "bird": "Bird"}
DYNAMIC_RANGE_DB = 40


def show_spectrogram(ax, res, title=None, labels=True):
    """Micro-Doppler spectrogram, normalised to its peak, 40 dB dynamic range."""
    if res.spectrogram is None:
        ax.text(0.5, 0.5, "no detection", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    s = to_db(res.spectrogram)
    s -= s.max()
    extent = [res.spec_times[0] * 1e3, res.spec_times[-1] * 1e3, res.spec_freqs[0] / 1e3, res.spec_freqs[-1] / 1e3]
    ax.imshow(s, aspect="auto", origin="lower", extent=extent, cmap="jet", vmin=-DYNAMIC_RANGE_DB, vmax=0)
    if title:
        ax.set_title(title, fontsize=10)
    if labels:
        ax.set_xlabel("Time [ms]")
        ax.set_ylabel("Doppler [kHz]")
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def plot_pipeline(results, path):
    """One row per target, one column per processing stage."""
    fig, axes = plt.subplots(len(results), 4, figsize=(18, 4 * len(results)))
    col_titles = ["1. Raw I/Q (received)", "2. Pulse compressed + clutter removed",
                  "3. Range-Doppler map + CFAR", "4. Micro-Doppler spectrogram"]

    for row, (name, data, res) in enumerate(results):
        ax = axes[row]
        rng_km = res.range_axis / 1e3
        t_ms = data.time_axis * 1e3

        # 1. Raw data: clutter and noise dominate, the target cannot be seen
        raw = to_db(np.abs(data.iq) ** 2)
        ax[0].imshow(raw, aspect="auto", origin="lower", cmap="viridis",
                     extent=[data.range_axis[0] / 1e3, data.range_axis[-1] / 1e3, t_ms[0], t_ms[-1]],
                     vmin=raw.max() - 50, vmax=raw.max())
        ax[0].set_xlabel("Range [km]")
        ax[0].set_ylabel(f"{TITLES[name]}\n\nTime [ms]", fontsize=11)

        # 2. After pulse compression and clutter filter: the target track appears
        clean = to_db(np.abs(res.filtered) ** 2)
        ax[1].imshow(clean, aspect="auto", origin="lower", cmap="viridis",
                     extent=[rng_km[0], rng_km[-1], t_ms[0], t_ms[-1]],
                     vmin=clean.max() - 40, vmax=clean.max())
        ax[1].set_xlabel("Range [km]")
        ax[1].set_ylabel("Time [ms]")

        # 3. Range-Doppler map with CFAR detections
        rd = to_db(res.rd_power)
        ax[2].imshow(rd, aspect="auto", origin="lower", cmap="viridis",
                     extent=[rng_km[0], rng_km[-1], res.doppler_axis[0] / 1e3, res.doppler_axis[-1] / 1e3],
                     vmin=rd.max() - 60, vmax=rd.max())
        d_idx, r_idx = np.nonzero(res.detections)
        if len(d_idx):
            ax[2].scatter(rng_km[r_idx], res.doppler_axis[d_idx] / 1e3, s=2, c="red", label="CFAR detection")
            ax[2].legend(loc="upper right", fontsize=8, markerscale=4)
        ax[2].set_xlabel("Range [km]")
        ax[2].set_ylabel("Doppler [kHz]")

        # 4. Micro-Doppler fingerprint
        show_spectrogram(ax[3], res)

        if row == 0:
            for a, t in zip(ax, col_titles):
                a.set_title(t, fontsize=12, fontweight="bold")

    fig.suptitle("Step 1: Radar signal processing chain (simulated data)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_fingerprints(results, path, zoom_khz=1.5):
    """The 4 fingerprints side by side: full Doppler band (top) and zoomed around the body line (bottom)."""
    fig, axes = plt.subplots(2, len(results), figsize=(5 * len(results), 8.5))
    for col, (name, data, res) in enumerate(results):
        tgt = data.target
        show_spectrogram(axes[0, col], res, title=f"{TITLES[name]}\n(radial speed {abs(tgt.radial_velocity):.0f} m/s)")
        if res.spectrogram is not None:
            # Longer STFT window for the zoom: finer Doppler detail around the body line
            spec, freqs, times = micro_doppler_spectrogram(res.filtered, data.config, res.target_cell,
                                                           n_cells=2, nperseg=512, hop=16)
            show_spectrogram(axes[1, col], replace(res, spectrogram=spec, spec_freqs=freqs, spec_times=times))
            body_khz = freqs[np.argmax(spec.mean(axis=1))] / 1e3
            axes[1, col].set_ylim(body_khz - zoom_khz, body_khz + zoom_khz)
        else:
            show_spectrogram(axes[1, col], res)
    axes[0, 0].annotate("Full band", xy=(-0.35, 0.5), xycoords="axes fraction", rotation=90,
                        va="center", fontsize=12, fontweight="bold")
    axes[1, 0].annotate(f"Zoom +/-{zoom_khz} kHz\naround body", xy=(-0.35, 0.5), xycoords="axes fraction",
                        rotation=90, va="center", ha="center", fontsize=12, fontweight="bold")
    fig.suptitle("Micro-Doppler fingerprints: each target type leaves a different pattern",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.02, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_variety(sim, rng, snr_db, path, n_examples=5):
    """Several random examples per class: the variation the AI must learn to handle."""
    names = list(TARGET_CLASSES)
    fig, axes = plt.subplots(len(names), n_examples, figsize=(3 * n_examples, 2.6 * len(names)))
    for i, name in enumerate(names):
        for j in range(n_examples):
            data = sim.simulate(random_target(name, rng), snr_db=snr_db)
            show_spectrogram(axes[i, j], process(data), labels=False)
        axes[i, 0].set_ylabel(TITLES[name], fontsize=11)
        axes[i, 0].yaxis.label.set_visible(True)
    fig.suptitle("Random examples per target (different speed, size, angle, blades...)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Step 1 radar simulation demo")
    parser.add_argument("--seed", type=int, default=3, help="random seed")
    parser.add_argument("--snr", type=float, default=10.0, help="raw per-pulse target SNR [dB]")
    parser.add_argument("--cnr", type=float, default=30.0, help="clutter-to-noise ratio [dB]")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    sim = RadarSimulator(rng=rng)
    print(sim.cfg.summary(), "\n")

    results = []
    for name in TARGET_CLASSES:
        tgt = random_target(name, rng)
        data = sim.simulate(tgt, snr_db=args.snr, cnr_db=args.cnr)
        res = process(data)
        results.append((name, data, res))
        print(f"{TITLES[name]:<17} range={tgt.range0 / 1e3:5.1f} km  speed={abs(tgt.radial_velocity):5.0f} m/s  "
              f"detected={'yes' if res.target_cell is not None else 'NO'}")

    plot_pipeline(results, OUT_DIR / "step1_pipeline.png")
    plot_fingerprints(results, OUT_DIR / "step1_fingerprints.png")
    plot_variety(sim, rng, args.snr, OUT_DIR / "step1_variety.png")
    print(f"\nFigures saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
