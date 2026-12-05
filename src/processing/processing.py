"""
Signal processing chain: raw I/Q data -> clean micro-Doppler "fingerprint".

    Raw I/Q (pulses x samples)
      -> 1. Pulse compression     matched filter, sharp peak at the target range
      -> 2. Clutter removal       high-pass filter in slow time (removes ~0 Hz ground echoes)
      -> 3. Range-Doppler map     FFT over slow time: where is it and how fast
      -> 4. CFAR detection        automatic "a target is here" with a constant false-alarm rate
      -> 5. Spectrogram (STFT)    Doppler vs time of the target's range cell = micro-Doppler

These are the standard blocks of a pulse-Doppler radar chain (P.C -> FFT -> Clutter -> Detect).
Every step is a separate function so that it can be shown and tested on its own.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from src.simulator.radar_config import SPEED_OF_LIGHT, RadarConfig
from src.simulator.simulator import RadarData, lfm_chirp


def to_db(x: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Power -> decibels."""
    return 10 * np.log10(np.maximum(x, floor))


# ----------------------------------------------------------------------------
# 1. Pulse compression
# ----------------------------------------------------------------------------

def pulse_compression(iq: np.ndarray, chirp: np.ndarray, window: bool = True) -> np.ndarray:
    """
    Matched filter: correlate every pulse with the transmitted chirp.
    The 5 us echo is squeezed into a sharp peak (about 30 m wide) and the
    signal-to-noise ratio improves by the time-bandwidth product (25, about 14 dB).

    A Hamming window on the reference lowers the range sidelobes (false
    "ghost" peaks next to a strong target).

    Output: (n_pulses, n_cells). Cell i corresponds to an echo that started at sample i.
    """
    ref = chirp * np.hamming(len(chirp)) if window else chirp
    ref = ref / np.linalg.norm(ref)
    n_r = iq.shape[1]
    n_cells = n_r - len(chirp)
    n_fft = int(2 ** np.ceil(np.log2(n_r + len(chirp) - 1)))
    out = np.fft.ifft(np.fft.fft(iq, n_fft, axis=1) * np.conj(np.fft.fft(ref, n_fft))[None, :], axis=1)
    return out[:, :n_cells]


# ----------------------------------------------------------------------------
# 2. Clutter removal
# ----------------------------------------------------------------------------

def clutter_removal(x: np.ndarray, cfg: RadarConfig, method: str = "highpass", cutoff_hz: float = 150.0) -> np.ndarray:
    """
    Remove echoes from stationary objects (ground, buildings). They sit near 0 Hz Doppler.

    method:
      "highpass" : Butterworth high-pass filter along slow time (default). Removes |f| < cutoff_hz.
      "mti"      : classic 3-pulse MTI canceller  y[m] = x[m] - 2 x[m-1] + x[m-2]
      "mean"     : subtract the average of every range cell (removes only exact 0 Hz)
      "none"     : no clutter removal

    Side effect (also true in real radars): very slow targets (a hovering drone body)
    are removed too. Their rotating parts (micro-Doppler) survive, so they can still be seen.
    """
    if method == "none":
        return x
    if method == "mean":
        return x - x.mean(axis=0, keepdims=True)
    if method == "mti":
        y = np.zeros_like(x)
        y[2:] = x[2:] - 2 * x[1:-1] + x[:-2]
        return y
    if method == "highpass":
        sos = signal.butter(4, cutoff_hz, btype="highpass", fs=cfg.prf, output="sos")
        return signal.sosfiltfilt(sos, x, axis=0)
    raise ValueError(f"unknown clutter removal method: {method}")


# ----------------------------------------------------------------------------
# 3. Range-Doppler map
# ----------------------------------------------------------------------------

def range_doppler_map(x: np.ndarray, cfg: RadarConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    FFT over slow time for every range cell.
    Returns power (n_doppler, n_cells) with 0 Hz in the middle, and the Doppler axis [Hz].
    """
    win = np.hanning(x.shape[0])[:, None]
    spec = np.fft.fftshift(np.fft.fft(x * win, axis=0), axes=0)
    freqs = np.fft.fftshift(np.fft.fftfreq(x.shape[0], d=cfg.pri))
    return np.abs(spec) ** 2, freqs


# ----------------------------------------------------------------------------
# 4. CFAR detection
# ----------------------------------------------------------------------------

def cfar_2d(power: np.ndarray, guard: tuple[int, int] = (8, 2), train: tuple[int, int] = (16, 4),
            pfa: float = 1e-6) -> np.ndarray:
    """
    Cell-Averaging CFAR on a range-Doppler power map.

    For every cell, the noise level is estimated from the surrounding "training"
    cells (skipping the nearby "guard" cells, which may contain the target itself).
    A cell is a detection when it is stronger than  alpha * noise_estimate.
    alpha is chosen so that pure noise crosses the threshold with probability pfa.

    guard, train : (doppler cells, range cells) on each side
    Returns a boolean mask of detections (same shape as power).
    """
    gd, gr = guard
    td, tr = train
    kd, kr = gd + td, gr + tr
    kernel = np.ones((2 * kd + 1, 2 * kr + 1))
    kernel[td:td + 2 * gd + 1, tr:tr + 2 * gr + 1] = 0      # cut out guard cells + cell under test
    n_train = kernel.sum()
    alpha = n_train * (pfa ** (-1 / n_train) - 1)

    # Doppler axis wraps around (it is periodic); range axis is extended at the edges
    padded = np.pad(power, ((kd, kd), (0, 0)), mode="wrap")
    padded = np.pad(padded, ((0, 0), (kr, kr)), mode="edge")
    noise = signal.fftconvolve(padded, kernel, mode="valid") / n_train
    return power > alpha * noise


def find_target_cell(power: np.ndarray, detections: np.ndarray, doppler_axis: np.ndarray | None = None,
                     notch_hz: float = 0.0) -> int | None:
    """
    Range cell holding the most detected energy (the target), or None if nothing was detected.

    notch_hz : ignore detections with |Doppler| < notch_hz. Strong clutter residue near 0 Hz
               would otherwise be mistaken for the target. A hovering drone's body sits in
               this zone too, but its propellers (micro-Doppler) are outside it and still found.
    """
    if doppler_axis is not None and notch_hz > 0:
        detections = detections & (np.abs(doppler_axis) >= notch_hz)[:, None]
    energy = np.sum(np.where(detections, power, 0.0), axis=0)
    if energy.max() <= 0:
        return None
    return int(np.argmax(energy))


def target_contrast_db(rd_power: np.ndarray, doppler_axis: np.ndarray, cell: int | None,
                       notch_hz: float = 300.0) -> float:
    """
    How clearly range cell `cell` stands out, in dB: for every Doppler bin (outside the clutter
    notch) its power is divided by the median power of that SAME bin over all range cells, and
    the largest ratio is returned.

    Why per Doppler bin: clutter residue and noise are spread over every range cell at a given
    Doppler, while a real target sits in one or two cells. Used to decide whether a CFAR hit is
    a real target - CFAR alone (pfa 1e-6 on ~900k cells) gives about one false cell per map.
    """
    if cell is None:
        return 0.0
    keep = np.abs(doppler_axis) >= notch_hz
    p = rd_power[keep]
    return float(10 * np.log10(np.max(p[:, cell] / np.median(p, axis=1))))


# ----------------------------------------------------------------------------
# 5. Micro-Doppler spectrogram
# ----------------------------------------------------------------------------

def micro_doppler_spectrogram(
    x: np.ndarray,
    cfg: RadarConfig,
    cell: int,
    n_cells: int = 1,
    nperseg: int = 128,
    hop: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Short-Time Fourier Transform over slow time of the target's range cell(s).
    Shows how the Doppler content changes with time:
    rotating blades -> sinusoidal lines and flashes, wings -> slow waves.

    n_cells : also include this many neighbouring cells on each side (the target
              may spread over adjacent cells). Their powers are added.
    Returns power (n_freq, n_frames), Doppler axis [Hz], time axis [s].
    """
    lo, hi = max(cell - n_cells + 1, 0), min(cell + n_cells, x.shape[1])
    total = None
    for c in range(lo, hi):
        f, t, z = signal.stft(x[:, c], fs=cfg.prf, window="hann", nperseg=nperseg,
                              noverlap=nperseg - hop, return_onesided=False, boundary=None, padded=False)
        p = np.abs(z) ** 2
        total = p if total is None else total + p
    order = np.argsort(f)                                   # put negative frequencies first
    return total[order], f[order], t


# ----------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------

@dataclass
class ProcessingResult:
    compressed: np.ndarray          # after pulse compression   (pulses, cells)
    filtered: np.ndarray            # after clutter removal     (pulses, cells)
    rd_power: np.ndarray            # range-Doppler power       (doppler, cells)
    doppler_axis: np.ndarray        # Hz
    range_axis: np.ndarray          # m
    detections: np.ndarray          # CFAR mask                 (doppler, cells)
    target_cell: int | None         # range cell of the target
    spectrogram: np.ndarray | None  # micro-Doppler power       (freq, frames)
    spec_freqs: np.ndarray | None   # Hz
    spec_times: np.ndarray | None   # s
    wavelength: float               # m

    @property
    def velocity_axis(self) -> np.ndarray:
        """Doppler axis as radial velocity [m/s] (+ = approaching)."""
        return self.doppler_axis * self.wavelength / 2


def process(
    data: RadarData,
    clutter_method: str = "highpass",
    clutter_cutoff_hz: float = 150.0,
    pfa: float = 1e-6,
    spectrogram_cells: int = 2,
    detection_notch_hz: float = 300.0,
) -> ProcessingResult:
    """Run the whole chain on one RadarData sample."""
    cfg = data.config
    chirp = lfm_chirp(cfg)

    compressed = pulse_compression(data.iq, chirp)
    filtered = clutter_removal(compressed, cfg, clutter_method, clutter_cutoff_hz)
    rd_power, doppler_axis = range_doppler_map(filtered, cfg)
    detections = cfar_2d(rd_power, pfa=pfa)
    cell = find_target_cell(rd_power, detections, doppler_axis, detection_notch_hz)

    spec = freqs = times = None
    if cell is not None:
        spec, freqs, times = micro_doppler_spectrogram(filtered, cfg, cell, n_cells=spectrogram_cells)

    dr = SPEED_OF_LIGHT / (2 * cfg.sample_rate)
    range_axis = data.window_start + np.arange(compressed.shape[1]) * dr

    return ProcessingResult(compressed, filtered, rd_power, doppler_axis, range_axis,
                            detections, cell, spec, freqs, times, cfg.wavelength)


if __name__ == "__main__":
    import time

    from src.simulator.simulator import RadarSimulator
    from src.simulator.targets import TARGET_CLASSES, random_target

    rng = np.random.default_rng(1)
    sim = RadarSimulator(rng=rng)
    cfg = sim.cfg
    dr = SPEED_OF_LIGHT / (2 * cfg.sample_rate)

    for name in TARGET_CLASSES:
        tgt = random_target(name, rng)
        data = sim.simulate(tgt, snr_db=-5.0, cnr_db=30.0)
        t0 = time.perf_counter()
        res = process(data)
        dt = time.perf_counter() - t0

        true_cell = int(round((tgt.range0 - data.window_start) / dr))
        raw_snr = 10 * np.log10(np.mean(np.abs(data.iq) ** 2))
        clutter_before = to_db(np.mean(np.abs(res.compressed) ** 2))
        clutter_after = to_db(np.mean(np.abs(res.filtered) ** 2))
        print(f"{name:<11} time={dt:4.2f}s  detections={res.detections.sum():5d}  "
              f"target cell: true={true_cell} found={res.target_cell}  "
              f"power before/after clutter filter={clutter_before:5.1f}/{clutter_after:5.1f} dB  "
              f"spectrogram={None if res.spectrogram is None else res.spectrogram.shape}")
