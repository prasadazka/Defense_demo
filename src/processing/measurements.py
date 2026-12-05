"""
Numbers MEASURED from the processed radar data, for the dashboard's Detection Report.

Nothing here looks at the simulated truth: every value comes from the range-Doppler map or
the micro-Doppler spectrogram of the detected range cell, as it would on a real radar.

  radial_velocity_ms : Doppler of the strongest bin in the target's range cell
                       (sign: + = moving away, - = approaching; folds above +-PRF/2)
  radial_velocity    : the same, checked and unfolded for the report (radial_velocity_report):
                       - "body not seen" when the strongest line is not a steady body line
                         (the body is in the clutter notch, so a propeller/blade line was found)
                       - unfolded with the range rate (range migration during the dwell) and the
                         tracker speed, as a real radar resolves Doppler ambiguity
  doppler_spread_ms  : how far the moving parts' echoes reach from the body line (m/s, peak-hold)
                       in THIS look: a lower bound on blade-tip speed (a flash may not occur)
  flash_rate_hz      : fastest clearly periodic blade-flash rate, if any (main OR tail rotor)

Run the self-test (compares the measurements with the simulated truth):
    .venv\\Scripts\\python -m src.processing.measurements
"""

import numpy as np

SPREAD_ABOVE_NOISE_DB = 12.0     # peak-hold bins this far above the spectrogram's median count as "echo"
FLASH_MIN_CORRELATION = 0.45     # autocorrelation peak needed to call the flashes periodic
                                 # (0.35 gave false flash rates on a few fighters; scratch test, round 2)
BODY_LINE_MAX_PEAK_DB = 6.0      # a body line is steady: its strongest moment is at most this far above
                                 # its median over time. Blade/propeller lines are bursts (median ~8-17 dB lower)
BODY_LINE_MIN_LEVEL_DB = 6.0     # ... and always there: its median over time is this far above the noise floor
                                 # (both chosen so that no drone propeller line was reported as the body)
RANGE_RATE_AGREE = (5.0, 0.2)    # a line that is not steady (a flapping bird) still counts as the body if the
                                 # range rate agrees with it within 5 m/s + 20 % (round-3 test: 17 % of birds
                                 # had a good reading hidden as "not seen")
TRACK_SPEED_SIGMA = (2.0, 0.05)  # tracker speed error: max(2 m/s, 5 %) - as src.ai.data.measure_features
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


def body_line_check(spec: np.ndarray, freqs: np.ndarray, f_hz: float, prf: float) -> tuple[float, float]:
    """
    Is the spectrogram line at Doppler f_hz a steady body line?
    Returns (peak_db, level_db): max over time / median over time, and median over time / noise floor.
    """
    b = int(np.argmin(np.abs((freqs - f_hz + prf / 2) % prf - prf / 2)))
    row = spec[np.arange(b - 1, b + 2) % len(freqs)].sum(axis=0)     # +-1 bin: a line between two bins
    med = max(float(np.median(row)), 1e-30)
    return (float(10 * np.log10(row.max() / med)),
            float(10 * np.log10(med / max(3 * float(np.median(spec)), 1e-30))))


def range_rate_ms(filtered: np.ndarray, pri: float, cell: int, f_hz: float, cell_m: float) -> float:
    """
    Range rate from range migration: the target's range in the first and the second half of
    the dwell (Doppler-filtered at f_hz, peak interpolated). Coarse (about +-30 m/s), but the
    Doppler folds are 450 m/s apart, so it is enough to pick the right fold.
    """
    n = filtered.shape[0] // 2
    win = np.hanning(n)[:, None]
    freqs = np.fft.fftfreq(n, d=pri)
    k = int(np.argmin(np.abs((freqs - f_hz + 0.5 / pri) % (1 / pri) - 0.5 / pri)))
    pos = []
    for half in (filtered[:n], filtered[n:2 * n]):
        sp = np.fft.fft(half * win, axis=0)
        p = (np.abs(sp[(np.arange(k - 2, k + 3)) % n]) ** 2).sum(axis=0)
        lo, hi = max(cell - 8, 0), min(cell + 9, p.size)
        seg = np.log(p[lo:hi] + 1e-30)
        j = int(np.argmax(seg))
        d = 0.0
        if 0 < j < len(seg) - 1:
            den = seg[j - 1] - 2 * seg[j] + seg[j + 1]
            d = 0.5 * (seg[j - 1] - seg[j + 1]) / den if den != 0 else 0.0
        pos.append(lo + j + d)
    return float((pos[1] - pos[0]) * cell_m / (n * pri))


def radial_velocity_report(res, cfg, track_speed: float, cell_m: float, notch_hz: float = 300.0) -> dict:
    """
    Radial velocity for the Detection report, with its status:
      "measured"      : the steady body line, inside the unambiguous interval
      "unfolded"      : the body line folded (|v| > PRF/2 in Doppler); the fold was chosen with the
                        range rate, among the folds the tracker speed allows
      "body not seen" : no steady body line, and the range rate does not confirm the reading: the
                        line is a burst (blades/propellers), so the body is hidden in the clutter
                        notch (|v| < ~4.5 m/s) or too weak: no value is given
    A line counts as the body if it is steady and always there, OR if it is always there and the
    range rate (body motion measured from range migration) agrees with it.
    """
    cell, lam = res.target_cell, cfg.wavelength
    v = radial_velocity_ms(res.rd_power, res.doppler_axis, cell, lam, notch_hz)
    f = -2 * v / lam
    out = {"radial_velocity_ms": None, "radial_status": "body not seen", "radial_folded_ms": round(v, 1),
           "range_rate_ms": None}
    peak_db, level_db = body_line_check(res.spectrogram, res.spec_freqs, f, cfg.prf)
    if level_db < BODY_LINE_MIN_LEVEL_DB:
        return out
    rr = range_rate_ms(res.filtered, cfg.pri, cell, f, cell_m)
    out["range_rate_ms"] = round(rr, 1)
    vfold = cfg.prf * lam / 2                                    # 450 m/s between folds
    cands = v + vfold * np.arange(-2, 3)
    limit = track_speed + 3 * max(TRACK_SPEED_SIGMA[0], TRACK_SPEED_SIGMA[1] * track_speed)
    allowed = cands[np.abs(cands) <= limit]
    tracker_ok = allowed.size > 0
    if not tracker_ok:
        allowed = cands[2:3]                                     # tracker disagrees: keep the reading as it is
    best = float(allowed[np.argmin(np.abs(allowed - rr))])
    agrees = tracker_ok and abs(best - rr) <= RANGE_RATE_AGREE[0] + RANGE_RATE_AGREE[1] * abs(best)
    if peak_db > BODY_LINE_MAX_PEAK_DB and not agrees:
        return out
    out.update(radial_velocity_ms=round(best, 1), radial_status="measured" if abs(best - v) < 1e-6 else "unfolded")
    return out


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
    from src.simulator.radar_config import SPEED_OF_LIGHT
    from src.simulator.simulator import RadarSimulator
    from src.simulator.targets import TARGET_CLASSES, random_target

    rng = np.random.default_rng(3)
    sim = RadarSimulator(rng=rng)
    cfg = sim.cfg
    lam = cfg.wavelength
    cell_m = SPEED_OF_LIGHT / (2 * cfg.sample_rate)
    tip = {"fighter": lambda t: 2 * np.pi * t.engine_radius * t.engine_rot_rate * np.sin(t.blade_tilt),
           "helicopter": lambda t: 2 * np.pi * t.main_radius * t.main_rot_rate * np.cos(t.elevation),
           "drone": lambda t: 2 * np.pi * t.prop_radius * t.prop_rot_rate * np.cos(t.elevation),
           "bird": lambda t: 2 * np.pi * t.flap_freq * t.flap_amp * t.wing_length}
    mult = lambda n: n if n % 2 == 0 else 2 * n           # flashes per revolution
    print("Dashboard clutter conditions, SNR -5 / 0 / +10 dB mixed, 60 scans per type.")
    print("radial: value given & within 3 m/s of the TRUE radial velocity (not folded) | wrong value given | 'body not seen'")
    for name in TARGET_CLASSES:
        status, ratio, flashes = [], [], []
        for _ in range(60):
            tgt = random_target(name, rng)
            res = process(sim.simulate(tgt, snr_db=float(rng.choice([-5.0, 0.0, 10.0])), cnr_db=rng.uniform(20, 45),
                                       clutter_spread=rng.uniform(0.1, 1.0)))     # as in the dashboard
            if res.target_cell is None:
                continue
            track = abs(tgt.speed + rng.normal() * max(TRACK_SPEED_SIGMA[0], TRACK_SPEED_SIGMA[1] * tgt.speed))
            rv = radial_velocity_report(res, cfg, track, cell_m)
            v = rv["radial_velocity_ms"]
            status.append("none" if v is None else "ok" if abs(v - tgt.radial_velocity) < 3 else "wrong")
            ratio.append(doppler_spread_ms(res.spectrogram, res.spec_freqs, lam, cfg.prf) / max(tip[name](tgt), 1.0))
            fr = flash_rate_hz(res.spectrogram, res.spec_freqs, res.spec_times)
            if name == "helicopter":
                flashes.append((fr, mult(tgt.n_main_blades) * tgt.main_rot_rate, mult(tgt.n_tail_blades) * tgt.tail_rot_rate))
            else:
                flashes.append((fr, None, None))
        st = np.array(status)
        print(f"{name:<11} radial: correct {np.mean(st == 'ok'):4.0%}  wrong {np.mean(st == 'wrong'):4.0%}  "
              f"not seen {np.mean(st == 'none'):4.0%}  | spread / true tip speed: median {np.median(ratio):4.2f}, "
              f"under half {np.mean(np.array(ratio) < 0.5):4.0%}")
        if name == "helicopter":
            main = np.mean([fr is not None and abs(fr / a - 1) < 0.1 for fr, a, _ in flashes])
            tail = np.mean([fr is not None and abs(fr / b - 1) < 0.1 for fr, _, b in flashes])
            print(f"{'':<11} flash rate reported {np.mean([f[0] is not None for f in flashes]):4.0%}: "
                  f"main rotor (within 10 %) {main:4.0%}, tail rotor {tail:4.0%}")
        else:
            print(f"{'':<11} periodic flashes reported: {np.mean([fr is not None for fr, _, _ in flashes]):4.0%}")
