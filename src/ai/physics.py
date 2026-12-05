"""
Physics check on the AI's answer: speed limits that real aircraft cannot break.

The neural network sees the spectrogram and the track speed, but at very low SNR it can
still answer "fighter" for a target the tracker measures at 20 m/s. No fighter can fly
that slowly: below its stall speed it falls out of the sky. Such answers are vetoed here.

Rule: each class may have a minimum and/or maximum flight speed. The measured speed has an
error (sigma = 5 %, at least 2 m/s, as in src.ai.data), so the rule is soft:

    P(class is possible) = P(true speed inside the class limits | measured speed)

The AI's probabilities are multiplied by this and re-normalised. Far inside the limits
nothing changes; near a limit the class is only partly suppressed; far outside it is removed.

IMPORTANT: the speed is the TRACK speed (ground speed from the tracker, measured over
seconds), not the radial (Doppler) speed. A fighter flying across the beam has almost zero
radial speed, so a Doppler-only rule would be wrong.

Limits are typical public values with a safety margin. They are a starting point, to be
confirmed by radar / aircraft domain experts for the real system:
  fighter    >= 50 m/s   (180 km/h; fighters stall at about 60-75 m/s; no hover-capable jets assumed)
  helicopter <= 120 m/s  (430 km/h; the conventional helicopter speed record is about 111 m/s)
  bird       <= 100 m/s  (level flight is below about 45 m/s; a diving falcon can reach about 90 m/s)
  drone      : no limit  (jet-powered and fixed-wing drones can be fast)
"""

import numpy as np
from scipy.special import ndtr          # standard normal CDF

from src.ai.data import SPEED_ERROR_FRACTION, SPEED_ERROR_MIN

SPEED_LIMITS = {                        # class -> (min m/s, max m/s); None = no limit
    "fighter": (50.0, None),
    "helicopter": (None, 120.0),
    "bird": (None, 100.0),
}


def decode_speed(features: np.ndarray) -> np.ndarray:
    """Encoded network feature (column 0, see src.ai.data.encode_features) -> measured speed in m/s."""
    return 10 ** (np.asarray(features)[..., 0] * 3) - 1


def possible(measured_speed: np.ndarray, class_names: list[str]) -> np.ndarray:
    """(N, C) probability that each class can fly at the true speed behind each measurement."""
    v = np.atleast_1d(np.asarray(measured_speed, dtype=np.float64))
    sigma = np.maximum(SPEED_ERROR_MIN, SPEED_ERROR_FRACTION * v)
    out = np.ones((len(v), len(class_names)))
    for c, name in enumerate(class_names):
        vmin, vmax = SPEED_LIMITS.get(name, (None, None))
        if vmin is not None:
            out[:, c] *= ndtr((v - vmin) / sigma)
        if vmax is not None:
            out[:, c] *= ndtr((vmax - v) / sigma)
    return out


def apply_speed_limits(probs: np.ndarray, measured_speed: np.ndarray, class_names: list[str]) -> np.ndarray:
    """AI probabilities (N, C) -> probabilities with physically impossible classes removed."""
    probs = np.asarray(probs, dtype=np.float64)
    gated = probs * possible(measured_speed, class_names)
    total = gated.sum(axis=1, keepdims=True)
    ok = total[:, 0] > 1e-9                       # if every class is ruled out, keep the AI's answer
    gated[ok] /= total[ok]
    gated[~ok] = probs[~ok]
    return gated


if __name__ == "__main__":
    names = ["fighter", "helicopter", "drone", "bird"]
    ai = np.array([[0.70, 0.30, 0.0, 0.0]] * 6)          # the AI leans towards "fighter"
    speeds = np.array([5, 20, 45, 50, 60, 300])
    print("AI says fighter 70 % / helicopter 30 %; after the physics check:")
    for v, p in zip(speeds, apply_speed_limits(ai, speeds, names)):
        print(f"  track speed {v:5.0f} m/s -> fighter {p[0]:5.1%}  helicopter {p[1]:5.1%}")
