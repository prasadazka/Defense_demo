"""
Real radar data: KTH / SAAB SIRS 1600, 77 GHz FMCW (public dataset, CC BY 4.0).

    A. Karlsson, M. Jansson, M. Hamalainen, "Model-Aided Drone Classification Using
    Convolutional Neural Networks", IEEE Radar Conference 2022, doi:10.1109/RadarConf2248738.2022.9764194
    Data: https://zenodo.org/records/5511912 (.mat)  /  https://zenodo.org/records/5896641 (.npy)

The file holds 130 measurements, 75,868 scan segments in total. Each segment:
    5 range cells (already range-compressed, ~1 m apart) x 256 sweeps (PRF 17 kHz -> 15 ms),
    complex I/Q, centred on the target. The antenna scans mechanically, so only the
    middle sweeps (54..203, 150 sweeps, as in the paper) see the target with full gain.

This module converts every segment into a micro-Doppler image with OUR processing chain
(same clutter removal and STFT spectrogram functions as for the simulated data):
    segment -> 5 x 150 slow-time signals -> clutter removal -> spectrogram of the
    3 centre range cells -> dB, normalised -> 64 x 64 uint8 image

Two labelled datasets are written:
    kth_3class.h5   : drone / bird / human          (experiment C1)
    kth_drones.h5   : D1 .. D6, which drone model   (experiment C2)
The corner reflector ('CR', a calibration object) is left out.
The paper's own train / val / test split is kept (meta "split": 1 / 2 / 3).

Run from the project root (the .mat file is read as data only, no code is executed):
    .venv\\Scripts\\python -m src.dataset.kth data/public/kth_77ghz/data_SAAB_SIRS_77GHz_FMCW.mat
"""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

from src.dataset.generate import spectrogram_to_image
from src.processing.processing import clutter_removal, micro_doppler_spectrogram
from src.simulator.radar_config import RadarConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The KTH radar described with our RadarConfig (used by the processing functions)
KTH_RADAR = RadarConfig(
    carrier_freq=77e9,
    bandwidth=160e6,
    prf=17e3,
    dwell_time=150 / 17e3,      # 150 sweeps used
)
N_RANGE, N_SWEEPS = 5, 256
SWEEPS = slice(54, 204)         # sweeps with the target in the main beam (as in the paper)
CENTRE_CELL = 2
IMAGE_SIZE = (64, 64)
STFT_NPERSEG, STFT_HOP = 64, 2

GROUPS = {
    "drone": ["D1", "D2", "D3", "D4", "D5", "D6"],
    "bird": ["seagull", "black-headed gull", "seagull and black-headed gull", "heron", "pigeon", "raven"],
    "human": ["human_walk", "human_run"],
}
DRONE_NAMES = {
    "D1": "DJI Matrice 200", "D2": "DJI Mavic 2 Pro", "D3": "DJI Phantom 3",
    "D4": "Custom FPV", "D5": "Custom Tarot 680", "D6": "Syma X23W",
}
SUBCLASS_TO_GROUP = {s: g for g, subs in GROUPS.items() for s in subs}


def segment_to_image(segment: np.ndarray) -> np.ndarray:
    """One 1280-sample complex segment -> 64 x 64 micro-Doppler image (uint8)."""
    x = segment.reshape(N_RANGE, N_SWEEPS)[:, SWEEPS].T            # (150 sweeps, 5 cells), like our (pulses, cells)
    x = clutter_removal(x, KTH_RADAR, method="mean")                 # remove the static (0 Hz) part
    spec, _, _ = micro_doppler_spectrogram(x, KTH_RADAR, cell=CENTRE_CELL, n_cells=2,
                                           nperseg=STFT_NPERSEG, hop=STFT_HOP)
    return spectrogram_to_image(spec, size=IMAGE_SIZE)


def convert(mat_path: Path, out_dir: Path) -> None:
    t0 = time.perf_counter()
    data = loadmat(str(mat_path))["data"]
    print(f"Loaded {mat_path.name}: {data.shape[0]} measurements ({time.perf_counter() - t0:.0f} s)")

    images, subclass, meas_id, rng_m, time_s, split, edge = [], [], [], [], [], [], []
    for i in range(data.shape[0]):
        label = str(np.squeeze(data[i, 0]))
        if label not in SUBCLASS_TO_GROUP:            # skip the corner reflector
            continue
        segs = data[i, 1]
        for k in range(segs.shape[1]):
            images.append(segment_to_image(segs[:, k]))
        n = segs.shape[1]
        subclass += [label] * n
        meas_id += [i] * n
        rng_m.append(np.ravel(data[i, 2]))
        time_s.append(np.ravel(data[i, 3]))
        split.append(np.ravel(data[i, 4]))
        edge.append(np.ravel(data[i, 5]))
        print(f"  measurement {i:3d}  {label:<30} {n:5d} segments  "
              f"({time.perf_counter() - t0:4.0f} s)", flush=True)

    images = np.stack(images)
    subclass = np.array(subclass)
    meta = {
        "measurement": np.array(meas_id, dtype=np.int32),
        "range_m": np.concatenate(rng_m).astype(np.float32),
        "time_s": np.concatenate(time_s).astype(np.float32),
        "split": np.concatenate(split).astype(np.int8),
        "edge": np.concatenate(edge).astype(np.int8),
    }
    del data

    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        "kth_3class.h5": (list(GROUPS), np.ones(len(subclass), bool),
                          lambda names: np.array([names.index(SUBCLASS_TO_GROUP[s]) for s in subclass])),
        "kth_drones.h5": (list(DRONE_NAMES), np.isin(subclass, list(DRONE_NAMES)),
                          lambda names: np.array([names.index(s) if s in names else -1 for s in subclass])),
    }
    for fname, (class_names, keep, make_labels) in datasets.items():
        labels = make_labels(class_names)[keep]
        with h5py.File(out_dir / fname, "w") as f:
            f.create_dataset("images", data=images[keep], compression="gzip", compression_opts=4)
            f.create_dataset("labels", data=labels.astype(np.int8))
            for k, v in meta.items():
                f.create_dataset(k, data=v[keep])
            f.create_dataset("subclass", data=subclass[keep].astype("S32"))
            f.attrs["class_names"] = class_names
            if fname == "kth_drones.h5":
                f.attrs["class_descriptions"] = [DRONE_NAMES[c] for c in class_names]
            f.attrs["image_size"] = IMAGE_SIZE
            f.attrs["source"] = "KTH / SAAB SIRS 1600 77 GHz FMCW, zenodo.org/records/5511912 (CC BY 4.0)"
            f.attrs["radar_config"] = KTH_RADAR.summary()
        print(f"\nSaved {out_dir / fname}: {keep.sum()} images")
        print(f"  {'class':<18}{'train':>7}{'val':>6}{'test':>6}")
        sp = meta["split"][keep]
        for c, name in enumerate(class_names):
            m = labels == c
            print(f"  {name:<18}{(m & (sp == 1)).sum():>7}{(m & (sp == 2)).sum():>6}{(m & (sp == 3)).sum():>6}")
    print(f"\nTotal time: {time.perf_counter() - t0:.0f} s")


def main():
    parser = argparse.ArgumentParser(description="Convert the KTH 77 GHz radar dataset to micro-Doppler images")
    parser.add_argument("mat", type=str, help="path to data_SAAB_SIRS_77GHz_FMCW.mat")
    parser.add_argument("--out", type=str, default="data/processed")
    args = parser.parse_args()
    out = Path(args.out)
    convert(Path(args.mat), out if out.is_absolute() else PROJECT_ROOT / out)


if __name__ == "__main__":
    main()
