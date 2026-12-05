"""
Radar configuration: all the settings that describe *our radar*.

Default values model a generic X-band pulse-Doppler radar, the kind used on
airborne fire-control and AEW platforms. They are generic textbook values, not
the parameters of any real radar.

Every other module (simulator, processing) reads its settings from here, so
changing the radar means changing only this file.
"""

from dataclasses import dataclass

SPEED_OF_LIGHT = 3e8  # m/s


@dataclass
class RadarConfig:
    # --- Transmitter ---
    carrier_freq: float = 10e9    # Hz. X-band (10 GHz)
    bandwidth: float = 5e6        # Hz. Chirp bandwidth -> sets range resolution
    pulse_width: float = 5e-6     # s.  Length of one transmitted pulse
    prf: float = 30e3             # Hz. Pulses per second (Pulse Repetition Frequency)

    # --- Receiver ---
    sample_rate: float = 10e6     # Hz. ADC sampling rate (complex I/Q)

    # --- Observation ---
    dwell_time: float = 0.2       # s.  How long we watch one target (one data sample)
    range_window: float = 1500.0  # m.  Length of the range window recorded around the target

    # ---------------- Derived values (calculated, not set) ----------------

    @property
    def wavelength(self) -> float:
        """lambda = c / f  -> 0.03 m at 10 GHz."""
        return SPEED_OF_LIGHT / self.carrier_freq

    @property
    def pri(self) -> float:
        """Pulse Repetition Interval: time between two pulses."""
        return 1.0 / self.prf

    @property
    def n_pulses(self) -> int:
        """Number of pulses in one dwell (slow-time samples)."""
        return int(round(self.dwell_time * self.prf))

    @property
    def n_pulse_samples(self) -> int:
        """ADC samples covering one transmitted pulse."""
        return int(round(self.pulse_width * self.sample_rate))

    @property
    def n_range_samples(self) -> int:
        """ADC samples recorded per pulse (fast-time): window + one pulse length."""
        return int(round(2 * self.range_window / SPEED_OF_LIGHT * self.sample_rate)) + self.n_pulse_samples

    @property
    def range_resolution(self) -> float:
        """Smallest distance between two targets that can be told apart: c / 2B."""
        return SPEED_OF_LIGHT / (2 * self.bandwidth)

    @property
    def max_unambiguous_range(self) -> float:
        """Beyond this distance echoes 'wrap around': c / (2 * PRF)."""
        return SPEED_OF_LIGHT / (2 * self.prf)

    @property
    def max_doppler(self) -> float:
        """Largest Doppler shift measured without aliasing: +/- PRF / 2."""
        return self.prf / 2

    @property
    def max_unambiguous_velocity(self) -> float:
        """Largest radial speed measured without aliasing: lambda * PRF / 4."""
        return self.wavelength * self.prf / 4

    @property
    def doppler_resolution(self) -> float:
        """Smallest Doppler difference we can resolve: 1 / dwell_time."""
        return 1.0 / self.dwell_time

    def summary(self) -> str:
        lines = [
            "Radar configuration",
            f"  Carrier frequency      : {self.carrier_freq / 1e9:.1f} GHz (wavelength {self.wavelength * 100:.1f} cm)",
            f"  Bandwidth / pulse      : {self.bandwidth / 1e6:.1f} MHz / {self.pulse_width * 1e6:.1f} us",
            f"  PRF                    : {self.prf / 1e3:.1f} kHz",
            f"  Dwell time             : {self.dwell_time * 1e3:.0f} ms -> {self.n_pulses} pulses",
            f"  Samples per pulse      : {self.n_range_samples}",
            f"  Range resolution       : {self.range_resolution:.1f} m",
            f"  Max unambiguous range  : {self.max_unambiguous_range / 1e3:.1f} km",
            f"  Max Doppler            : +/-{self.max_doppler / 1e3:.1f} kHz",
            f"  Max unambiguous speed  : +/-{self.max_unambiguous_velocity:.0f} m/s",
            f"  Doppler resolution     : {self.doppler_resolution:.1f} Hz",
        ]
        return "\n".join(lines)


if __name__ == "__main__":
    print(RadarConfig().summary())
