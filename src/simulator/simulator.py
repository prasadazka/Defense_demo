"""
Radar simulator: turns a target model into RAW I/Q DATA (complex numbers),
the same kind of data a real radar receiver records after its ADC.

Output shape:  (n_pulses, n_range_samples)  complex64
    rows    = slow time (pulse number, 6000 pulses in 0.2 s)
    columns = fast time (samples inside one pulse = range)

What goes into the raw signal:
  1. TARGET ECHO   Each scatterer reflects a delayed copy of the transmitted chirp.
                   delay  = 2R / c                    (tells the range)
                   phase  = -4*pi*R / wavelength      (changes with motion -> Doppler and micro-Doppler)
  2. CLUTTER       Reflections from the ground in every range cell. Almost stationary
                   (near-zero Doppler) but very strong.
  3. NOISE         Receiver thermal noise (complex white Gaussian, power = 1).

Simplifications (standard in radar simulation):
  - "Stop-and-hop": the target does not move during one pulse.
  - The radar platform is stationary (or its own motion is already compensated).
  - Fractional delays are placed on the sample grid by linear interpolation; the exact
    range information is carried by the carrier phase, which is computed exactly.
"""

from dataclasses import dataclass, field

import numpy as np

from src.simulator.radar_config import SPEED_OF_LIGHT, RadarConfig
from src.simulator.targets import Target


def lfm_chirp(cfg: RadarConfig) -> np.ndarray:
    """
    LFM chirp: the frequency sweeps from -B/2 to +B/2 during the pulse.
    A long chirp gives high energy; pulse compression later squeezes it into
    a sharp peak (range resolution c / 2B).
    """
    tau = np.arange(cfg.n_pulse_samples) / cfg.sample_rate
    k = cfg.bandwidth / cfg.pulse_width                     # chirp rate [Hz/s]
    return np.exp(1j * np.pi * k * (tau - cfg.pulse_width / 2) ** 2)


@dataclass
class RadarData:
    """One simulated observation (one dwell on one target)."""
    iq: np.ndarray                  # (n_pulses, n_range_samples) complex64, raw receiver data
    label: str                      # target class name, e.g. "helicopter"
    config: RadarConfig
    window_start: float             # m, range of the first fast-time sample
    snr_db: float                   # per-pulse raw SNR of the target body
    cnr_db: float                   # clutter-to-noise ratio
    target: Target | None = field(default=None, repr=False)

    @property
    def range_axis(self) -> np.ndarray:
        """Range [m] of each fast-time sample (echo start)."""
        dr = SPEED_OF_LIGHT / (2 * self.config.sample_rate)
        return self.window_start + np.arange(self.iq.shape[1]) * dr

    @property
    def time_axis(self) -> np.ndarray:
        """Slow time [s] of each pulse."""
        return np.arange(self.iq.shape[0]) * self.config.pri


class RadarSimulator:
    def __init__(
        self,
        config: RadarConfig | None = None,
        rng: np.random.Generator | None = None,
        reference_snr_db: float = 0.0,
    ):
        """
        reference_snr_db : raw per-pulse SNR of a 1 m^2 target at 10 km.
                           Used when snr_db is not given (radar equation: SNR ~ RCS / R^4).
        """
        self.cfg = config or RadarConfig()
        self.rng = rng or np.random.default_rng()
        self.reference_snr_db = reference_snr_db
        self._chirp = self.make_chirp()

    # ------------------------------------------------------------------
    # Transmitted waveform
    # ------------------------------------------------------------------

    def make_chirp(self) -> np.ndarray:
        return lfm_chirp(self.cfg)

    @property
    def chirp(self) -> np.ndarray:
        return self._chirp

    # ------------------------------------------------------------------
    # SNR from a simple radar equation
    # ------------------------------------------------------------------

    def radar_equation_snr_db(self, rcs: float, range_m: float) -> float:
        return (self.reference_snr_db
                + 10 * np.log10(rcs / 1.0)
                - 40 * np.log10(range_m / 10_000.0))

    # ------------------------------------------------------------------
    # Main function
    # ------------------------------------------------------------------

    def simulate(
        self,
        target: Target,
        snr_db: float | None = None,
        cnr_db: float = 30.0,
        clutter_spread: float = 0.5,
        add_noise: bool = True,
        target_position: float | None = None,
    ) -> RadarData:
        """
        target          : a Target from targets.py
        snr_db          : raw per-pulse SNR of the target body. None -> radar equation.
        cnr_db          : clutter-to-noise ratio [dB]. Set to None or -inf to disable clutter.
        clutter_spread  : clutter velocity spread [m/s] (trees and grass moving in the wind)
        target_position : where the target sits inside the recorded range window [m from its start].
                          None -> random. A real radar does not know in advance where the target
                          is; the processing chain (CFAR) has to find it.
        """
        cfg = self.cfg
        n_t, n_r = cfg.n_pulses, cfg.n_range_samples
        t = np.arange(n_t) * cfg.pri
        if target_position is None:
            margin = 150.0   # keep the whole target (plus its motion during the dwell) inside the window
            target_position = self.rng.uniform(margin, cfg.range_window - margin)
        window_start = target.range0 - target_position

        if snr_db is None:
            snr_db = self.radar_equation_snr_db(target.total_rcs, target.range0)

        # 1. Target: impulse response h[pulse, sample] (each scatterer is a weighted delta)
        h = self._target_response(target, t, window_start, snr_db)

        # 2. Clutter: added to the impulse response (ground also reflects the chirp)
        if cnr_db is not None and np.isfinite(cnr_db):
            h += self._clutter_response(n_t, n_r, cnr_db, clutter_spread)

        # 3. Convolve every pulse with the transmitted chirp -> received echo
        iq = self._convolve_with_chirp(h)

        # 4. Receiver noise
        if add_noise:
            iq += (self.rng.standard_normal(iq.shape) + 1j * self.rng.standard_normal(iq.shape)) / np.sqrt(2)

        return RadarData(
            iq=iq.astype(np.complex64),
            label=target.NAME,
            config=cfg,
            window_start=window_start,
            snr_db=float(snr_db),
            cnr_db=float(cnr_db) if cnr_db is not None else float("-inf"),
            target=target,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _target_response(self, target: Target, t: np.ndarray, window_start: float, snr_db: float) -> np.ndarray:
        cfg = self.cfg
        n_t, n_r = cfg.n_pulses, cfg.n_range_samples

        ranges, amps = target.scatterers(t, cfg.wavelength)       # both (T, K)

        # Scale amplitudes so that the body echo power = SNR (noise power = 1)
        scale = np.sqrt(10 ** (snr_db / 10) / target.total_rcs)
        # Carrier phase: this is where Doppler and micro-Doppler live
        weights = scale * amps * np.exp(-1j * 4 * np.pi * ranges / cfg.wavelength)

        # Delay in fast-time samples, relative to the window start
        delay = 2 * (ranges - window_start) / SPEED_OF_LIGHT * cfg.sample_rate
        i0 = np.floor(delay).astype(np.int64)
        frac = delay - i0
        valid = (i0 >= 0) & (i0 < n_r - 1)

        # Split each delta between the two nearest samples (linear interpolation)
        rows = np.broadcast_to(np.arange(n_t)[:, None], i0.shape)
        flat = (rows * n_r + i0)[valid]
        w = weights[valid]
        f = frac[valid]
        size = n_t * n_r
        h = (np.bincount(flat, weights=(w * (1 - f)).real, minlength=size)
             + 1j * np.bincount(flat, weights=(w * (1 - f)).imag, minlength=size)
             + np.bincount(flat + 1, weights=(w * f).real, minlength=size)
             + 1j * np.bincount(flat + 1, weights=(w * f).imag, minlength=size))
        return h.reshape(n_t, n_r)

    def _clutter_response(self, n_t: int, n_r: int, cnr_db: float, clutter_spread: float) -> np.ndarray:
        """
        Ground clutter: one reflector per range cell, slowly fluctuating in time.
        The fluctuation has a Gaussian Doppler spectrum centred at 0 Hz with
        width 2 * clutter_spread / wavelength.
        """
        cfg = self.cfg
        n_cells = n_r - cfg.n_pulse_samples          # range cells inside the window

        # White complex noise -> shaped in slow-time frequency by a Gaussian spectrum
        white = (self.rng.standard_normal((n_t, n_cells))
                 + 1j * self.rng.standard_normal((n_t, n_cells))) / np.sqrt(2)
        f = np.fft.fftfreq(n_t, d=cfg.pri)
        sigma_f = max(2 * clutter_spread / cfg.wavelength, 1.0)
        shape = np.exp(-f ** 2 / (4 * sigma_f ** 2))             # sqrt of a Gaussian PSD
        shape /= np.sqrt(np.mean(shape ** 2))                    # keep unit power
        process = np.fft.ifft(np.fft.fft(white, axis=0) * shape[:, None], axis=0)

        # Range texture: some cells (buildings, hills) are much stronger than others
        texture = self.rng.lognormal(0.0, 0.7, n_cells)
        texture /= texture.mean()

        # After convolution with the chirp, each sample sums n_pulse_samples cells
        power_per_cell = 10 ** (cnr_db / 10) / cfg.n_pulse_samples
        clutter = np.zeros((n_t, n_r), dtype=complex)
        clutter[:, :n_cells] = process * np.sqrt(power_per_cell * texture)[None, :]
        return clutter

    def _convolve_with_chirp(self, h: np.ndarray) -> np.ndarray:
        n_r = h.shape[1]
        n_fft = int(2 ** np.ceil(np.log2(n_r + len(self._chirp) - 1)))
        spectrum = np.fft.fft(h, n_fft, axis=1) * np.fft.fft(self._chirp, n_fft)[None, :]
        return np.fft.ifft(spectrum, axis=1)[:, :n_r]


if __name__ == "__main__":
    import time

    from src.simulator.targets import TARGET_CLASSES, random_target

    rng = np.random.default_rng(1)
    sim = RadarSimulator(rng=rng)
    cfg = sim.cfg
    print(f"Chirp: {len(sim.chirp)} samples, time-bandwidth product = {cfg.bandwidth * cfg.pulse_width:.0f}\n")

    def doppler_peak(data: RadarData, notch_hz: float) -> float:
        """Quick check: pulse-compress, take the target's range cell, find the Doppler peak."""
        n_fft = 256
        mf = np.fft.ifft(np.fft.fft(data.iq, n_fft, axis=1)
                         * np.conj(np.fft.fft(sim.chirp, n_fft))[None, :], axis=1)[:, :cfg.n_range_samples]
        spec = np.abs(np.fft.fft(mf, axis=0)) ** 2                # Doppler spectrum of every range cell
        freqs = np.fft.fftfreq(cfg.n_pulses, cfg.pri)
        spec[np.abs(freqs) < notch_hz, :] = 0                     # ignore the clutter region near 0 Hz
        k, _ = np.unravel_index(np.argmax(spec), spec.shape)
        return freqs[k]

    for name in TARGET_CLASSES:
        tgt = random_target(name, rng)
        expected = -2 * tgt.radial_velocity / cfg.wavelength
        expected = (expected + cfg.prf / 2) % cfg.prf - cfg.prf / 2  # wrapped into +/- PRF/2

        t0 = time.perf_counter()
        clean = sim.simulate(tgt, snr_db=0.0, cnr_db=None)
        dt = time.perf_counter() - t0
        cluttered = sim.simulate(tgt, snr_db=0.0, cnr_db=30.0)

        print(f"{name:<11} iq={clean.iq.shape} {clean.iq.dtype}  time={dt:4.2f}s  "
              f"body Doppler expected={expected / 1e3:6.2f} kHz | "
              f"measured: no clutter={doppler_peak(clean, 0) / 1e3:6.2f} kHz, "
              f"with clutter={doppler_peak(cluttered, 200) / 1e3:6.2f} kHz")
