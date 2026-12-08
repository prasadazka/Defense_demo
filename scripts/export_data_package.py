"""
Export a review package of the SIMULATED data, for a radar specialist to inspect.

Writes (default: deliverables/data_package_v1/):
  raw_iq_samples/<class>_<snr>dB_<k>.mat   raw receiver I/Q of single dwells (MATLAB v5, also readable
                                           with scipy.io.loadmat), plus radar settings, the full target
                                           truth and the fingerprint image our chain produced from it
  raw_iq_samples/empty_scene.mat           clutter + noise only (no target)
  processed_dataset/dataset_v2.h5          the training dataset (fingerprint images + labels + truth)
  processed_dataset/dataset_v2_metadata.csv the same per-sample values without images (opens in Excel)
  read_sample.m                            MATLAB script: load one file, plot raw / range-Doppler / spectrogram
  figures/                                 processing-chain and fingerprint figures

    .venv\\Scripts\\python -m scripts.export_data_package
"""

import argparse
import csv
import dataclasses
import shutil
from pathlib import Path

import h5py
import numpy as np
from scipy.io import savemat

from src.dataset.generate import spectrogram_to_image
from src.processing.processing import process
from src.simulator.radar_config import SPEED_OF_LIGHT, RadarConfig
from src.simulator.simulator import RadarSimulator, lfm_chirp
from src.simulator.targets import TARGET_CLASSES, random_target

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "data_package_v1"
SAMPLES = [(10.0, 0), (10.0, 1), (0.0, 0)]          # (SNR dB, index) per class: two strong, one weak
CNR_DB, CLUTTER_SPREAD = 30.0, 0.5
ANGLE_FIELDS = ("aspect", "elevation", "blade_tilt", "flap_amp")

READ_SAMPLE_M = r"""%% read_sample.m - load one simulated dwell and look at it
% Usage: edit the file name below and run. Needs only base MATLAB (Signal Processing Toolbox for spectrogram).
s = load(fullfile('raw_iq_samples', 'helicopter_10dB_0.mat'));
iq  = s.iq;                       % [pulses x fast-time samples] complex, raw receiver data
p   = s.radar;                    % radar settings
tr  = s.truth;                    % target truth (class, speed, range, rotor parameters ...)
fprintf('%s: speed %.1f m/s, radial %.1f m/s, range %.0f m, SNR %.1f dB\n', ...
        tr.class_name, tr.speed_ms, tr.radial_velocity_ms, tr.range0_m, tr.snr_db);

% 1. Pulse compression (matched filter with a Hamming-weighted copy of the chirp)
ref = s.chirp(:) .* hamming(numel(s.chirp));  ref = ref / norm(ref);
nfft = 2^nextpow2(size(iq,2) + numel(ref) - 1);
mf = ifft(fft(iq, nfft, 2) .* conj(fft(ref.', nfft, 2)), [], 2);
mf = mf(:, 1:size(iq,2) - numel(ref));
% 2. Clutter filter: 4th-order Butterworth high-pass at 150 Hz along slow time (zero phase)
[b, a] = butter(4, 150 / (p.prf_hz/2), 'high');
x = filtfilt(b, a, mf);
% 3. Range-Doppler map
rd = fftshift(fft(x .* hann(size(x,1)), [], 1), 1);
fd = (-size(x,1)/2 : size(x,1)/2-1) * p.prf_hz / size(x,1);
rng_m = s.window_start_m + (0:size(x,2)-1) * p.range_sample_m;
figure; imagesc(rng_m/1e3, fd/1e3, 10*log10(abs(rd).^2 + eps)); axis xy;
xlabel('Range [km]'); ylabel('Doppler [kHz]'); title('Range-Doppler map'); colorbar;
% 4. Micro-Doppler spectrogram of the target cell (cell chosen by our CFAR, 1-based)
c = s.target_cell_detected;
figure; spectrogram(x(:, c), hann(128), 128-16, 128, p.prf_hz, 'centered', 'yaxis');
title('Micro-Doppler spectrogram at the detected cell');
% 5. The fingerprint image our chain fed to the classifier
figure; imagesc(s.fingerprint); axis xy; colormap(jet); title('Fingerprint image (128 x 128)');
"""


def radar_struct(cfg: RadarConfig) -> dict:
    return {
        "carrier_hz": cfg.carrier_freq, "wavelength_m": cfg.wavelength, "bandwidth_hz": cfg.bandwidth,
        "pulse_width_s": cfg.pulse_width, "prf_hz": cfg.prf, "sample_rate_hz": cfg.sample_rate,
        "dwell_s": cfg.dwell_time, "n_pulses": cfg.n_pulses, "n_fast_time_samples": cfg.n_range_samples,
        "range_window_m": cfg.range_window, "range_sample_m": SPEED_OF_LIGHT / (2 * cfg.sample_rate),
        "range_resolution_m": cfg.range_resolution, "max_unambiguous_velocity_ms": cfg.max_unambiguous_velocity,
    }


def truth_struct(tgt, name: str, snr: float, cnr: float, spread: float) -> dict:
    d = {"class_name": name, "snr_db": snr, "cnr_db": cnr, "clutter_spread_ms": spread}
    if tgt is None:
        return d
    for k, v in dataclasses.asdict(tgt).items():
        key = k + ("_deg" if k in ANGLE_FIELDS else "")
        d[key] = float(np.degrees(v)) if k in ANGLE_FIELDS else (float(v) if not isinstance(v, int) else v)
    d["range0_m"] = d.pop("range0")
    d["radial_velocity_ms"] = d.pop("radial_velocity")
    d["speed_ms"] = d.pop("speed")
    d["body_rcs_m2"] = float(tgt.total_rcs)
    return d


def export_one(path: Path, name: str, snr: float, seed: int) -> str:
    rng = np.random.default_rng(seed)
    sim = RadarSimulator(rng=rng)
    cfg = sim.cfg
    empty = name == "empty"
    tgt = random_target("fighter" if empty else name, rng)
    data = sim.simulate(tgt, snr_db=-300.0 if empty else snr, cnr_db=CNR_DB, clutter_spread=CLUTTER_SPREAD)
    res = process(data)
    dr = SPEED_OF_LIGHT / (2 * cfg.sample_rate)
    true_cell = None if empty else int(round((tgt.range0 + tgt.radial_velocity * cfg.dwell_time / 2 - data.window_start) / dr))
    found = res.target_cell is not None
    mat = {
        "iq": data.iq,                                   # complex single, pulses x fast-time samples
        "chirp": lfm_chirp(cfg).astype(np.complex64),    # transmitted LFM pulse (fast-time samples)
        "radar": radar_struct(cfg),
        "truth": truth_struct(None if empty else tgt, name, snr if not empty else float("-inf"), CNR_DB, CLUTTER_SPREAD),
        "window_start_m": data.window_start,
        "target_cell_true": -1 if empty else true_cell + 1,          # 1-based (MATLAB)
        "target_cell_detected": res.target_cell + 1 if found else -1,
        "fingerprint": spectrogram_to_image(res.spectrogram) if found else np.zeros((128, 128), np.uint8),
        "seed": seed,
        "note": "SIMULATED data. Generic public parameter ranges, not the signature of any specific aircraft.",
    }
    savemat(path, mat, do_compression=False)
    status = "no detection" if not found else f"cell {res.target_cell + 1} (true {true_cell + 1})" if not empty else "detection (false alarm)"
    return f"{path.name:<28} {status}"


def export_metadata_csv(h5_path: Path, csv_path: Path) -> int:
    with h5py.File(h5_path, "r") as f:
        names = [str(c) for c in f.attrs["class_names"]]
        keys = [k for k in f.keys() if k not in ("images", "labels")]
        cols = {k: f[k][:] for k in keys}
        labels = f["labels"][:]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "class"] + keys)
        for i in range(len(labels)):
            w.writerow([i, names[labels[i]]] + [f"{cols[k][i]:.4g}" for k in keys])
    return len(labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=9000)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "raw_iq_samples").mkdir(parents=True, exist_ok=True)
    (out / "processed_dataset").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)

    seed = args.seed
    for name in TARGET_CLASSES:
        for snr, k in SAMPLES:
            print(export_one(out / "raw_iq_samples" / f"{name}_{snr:.0f}dB_{k}.mat", name, snr, seed), flush=True)
            seed += 1
    print(export_one(out / "raw_iq_samples" / "empty_scene.mat", "empty", 0.0, seed))

    h5 = ROOT / "data" / "processed" / "dataset_v2.h5"
    shutil.copy2(h5, out / "processed_dataset" / h5.name)
    n = export_metadata_csv(h5, out / "processed_dataset" / "dataset_v2_metadata.csv")
    print(f"dataset_v2.h5 copied, metadata CSV with {n} rows")
    for fig in ("step1_pipeline.png", "step1_fingerprints.png", "step2_dataset_samples.png"):
        src = ROOT / "outputs" / "figures" / fig
        if src.exists():
            shutil.copy2(src, out / "figures" / fig)
    (out / "read_sample.m").write_text(READ_SAMPLE_M.lstrip(), encoding="utf-8")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
