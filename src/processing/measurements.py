"""
Numbers MEASURED from the processed radar data, for the dashboard's Detection Report.

Nothing here looks at the simulated truth: every value comes from the range-Doppler map or
the micro-Doppler spectrogram of the detected range cell, as it would on a real radar.

  radial_velocity_ms : Doppler of the strongest bin in the target's range cell
                       (sign: + = moving away, - = approaching; folds above +-PRF/2)
  doppler_spread_ms  : how far the moving parts' echoes reach from the body line (m/s, peak-hold)
  flash_rate_hz      : repetition rate of blade flashes (broadband vertical lines), if any

Run the self-test (compares the measurements with the simulated truth):
    .venv\\Scripts\\python -m src.processing.measurements
"""

import numpy as np

SPREAD_ABOVE_NOISE_DB = 12.0     # peak-hold bins this far above the spectrogram's median count as "echo"
FLASH_MIN_CORRELATION = 0.35     # autocorrelation peak needed to call the flashes periodic
FLASH_RATE_RANGE_HZ = (5.0, 400.0)


def radial_velocity_ms(rd_power: np.ndarray, doppler_axis: np.ndarray, cell: int, wavelength: float,
                       notch_hz: float = 300.0) -> float:
    """
    Radial velocity from the strongest Doppler bin of the target's range cell, outside the
    clutter notch (|Doppler| < notch_hz holds clutter residue, not the target). A target slower
    than the notch (about 4.5 m/s at 10 GHz) cannot be measured: another line is reported.
    """
    col = np.where(np.abs(doppler_axis) >= notch_hz, rd_power[:, cell], 0.0)
    f = doppler_axis[int(np.argmax(col))]
    return float(-f * wavelength / 2)              # positive Doppler = approaching = negative range rate


def doppler_spread_ms(spec: np.ndarray, freqs: np.ndarray, wavelength: float, prf: float) -> float:
    """
    How far (m/s) the moving parts reach from the body line.

    Peak-hold over time: blade flashes are very short, so a time-averaged spectrum misses them.
    A Doppler bin counts as echo if its strongest moment is SPREAD_ABOVE_NOISE_DB above the
    median of the whole spectrogram. The distance to the body line is taken around the
    Doppler circle (the spectrum wraps at +-PRF/2).
    """
    s_db = 10 * np.log10(spec + 1e-30)
    strong = s_db.max(axis=1) > np.median(s_db) + SPREAD_ABOVE_NOISE_DB
    if not strong.any():
        return 0.0
    body = freqs[int(np.argmax(np.median(spec, axis=1)))]       # the steady line = the body
    df = np.abs(freqs[strong] - body)
    df = np.minimum(df, prf - df)
    return float(df.max() * wavelength / 2)


def flash_rate_hz(spec: np.ndarray, freqs: np.ndarray, times: np.ndarray) -> float | None:
    """
    Blade flashes are short broadband vertical lines. Their energy over time (body line
    excluded) is periodic; the first strong autocorrelation peak gives the flash period.
    Returns None when there is no clear periodic flashing (jets, birds, noise).
    """
    s_db = 10 * np.log10(spec + 1e-30)
    body = int(np.argmax(spec.mean(axis=1)))
    keep = np.ones(len(freqs), bool)
    keep[max(body - 3, 0):body + 4] = False                     # remove the body line
    e = s_db[keep].mean(axis=0)
    e = e - e.mean()
    if np.allclose(e, 0):
        return None
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    ac = ac / ac[0]
    dt = times[1] - times[0]
    lo = max(int(np.ceil(1 / (FLASH_RATE_RANGE_HZ[1] * dt))), 2)
    hi = min(int(1 / (FLASH_RATE_RANGE_HZ[0] * dt)), len(ac) // 2)
    if hi <= lo:
        return None
    seg = ac[lo:hi]
    # first local maximum above the threshold (the fundamental, not a multiple of it)
    for k in range(1, len(seg) - 1):
        if seg[k] >= FLASH_MIN_CORRELATION and seg[k] >= seg[k - 1] and seg[k] >= seg[k + 1]:
            return float(1 / ((lo + k) * dt))
    return None


if __name__ == "__main__":
    from src.processing.processing import process
    from src.simulator.simulator import RadarSimulator
    from src.simulator.targets import TARGET_CLASSES, random_target

    rng = np.random.default_rng(3)
    sim = RadarSimulator(rng=rng)
    lam = sim.cfg.wavelength
    vmax = sim.cfg.prf * lam / 4
    tip = {"fighter": lambda t: 2 * np.pi * t.engine_radius * t.engine_rot_rate * np.sin(t.blade_tilt),
           "helicopter": lambda t: 2 * np.pi * t.main_radius * t.main_rot_rate * np.cos(t.elevation),
           "drone": lambda t: 2 * np.pi * t.prop_radius * t.prop_rot_rate * np.cos(t.elevation),
           "bird": lambda t: 2 * np.pi * t.flap_freq * t.flap_amp * t.wing_length}
    for name in TARGET_CLASSES:
        rv_err, flashes, ratio = [], [], []
        for _ in range(30):
            tgt = random_target(name, rng)
            res = process(sim.simulate(tgt, snr_db=5.0, cnr_db=rng.uniform(20, 45),
                                       clutter_spread=rng.uniform(0.1, 1.0)))     # as in the dashboard
            if res.target_cell is None:
                continue
            true_rv = (tgt.radial_velocity + vmax) % (2 * vmax) - vmax          # folded like the radar sees it
            rv_err.append(abs(radial_velocity_ms(res.rd_power, res.doppler_axis, res.target_cell, lam) - true_rv))
            ratio.append(doppler_spread_ms(res.spectrogram, res.spec_freqs, lam, sim.cfg.prf) / max(tip[name](tgt), 1.0))
            fr = flash_rate_hz(res.spectrogram, res.spec_freqs, res.spec_times)
            if name == "helicopter":
                n = tgt.n_main_blades
                expected = (n if n % 2 == 0 else 2 * n) * tgt.main_rot_rate
                flashes.append((fr, expected))
            else:
                flashes.append((fr, None))
        rv_err = np.array(rv_err)
        print(f"{name:<11} radial velocity error: median {np.median(rv_err):5.1f} m/s, "
              f"within 3 m/s {np.mean(rv_err < 3):4.0%}  | spread / true tip speed, median {np.median(ratio):4.2f}")
        if name == "helicopter":
            ok = [fr is not None and abs(fr / ex - 1) < 0.1 for fr, ex in flashes]
            print(f"{'':<11} flash rate within 10 % of truth: {np.mean(ok):4.0%}   examples:",
                  [(None if fr is None else round(fr, 1), round(ex, 1)) for fr, ex in flashes[:6]])
        else:
            print(f"{'':<11} periodic flashes reported: {np.mean([fr is not None for fr, _ in flashes]):4.0%}")
