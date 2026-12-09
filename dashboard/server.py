"""
Demo dashboard server: runs the REAL chain for every scan and serves the dashboard page.

    button "Scan"  ->  simulator (raw I/Q)  ->  processing (clean + fingerprint)
                   ->  AI model (abhijna_v1)  ->  physics speed check  ->  answer on screen

Nothing is pre-computed or hard-coded: every scan simulates a new random target of the
chosen type (random size, speed, angle, blades...) under the chosen conditions.

Detection is decided WITHOUT the truth, as a real radar must: the strongest range cell is
accepted only if it stands out clearly from noise and clutter (thresholds measured on empty
scenes by scripts/calibrate_detection.py). If not, the radar looks at the SAME target again
with fresh noise, up to MAX_ATTEMPTS looks. The truth is used only afterwards, to tell the
tester whether the accepted detection really was the target ("on_target") - like the Reveal.

Local only: the server listens on 127.0.0.1 (this computer), uses no internet and no
extra packages (Python standard library + the project's own code).

Mystery target: the SERVER picks the type and keeps it; the scan answer carries no truth, and
none of the values that give the type away (range, speed, echo size, reasons, radial velocity),
until the page asks /api/reveal (Reveal button, or the next scan). So neither the page nor the
browser's network log shows them before Reveal.

Login: a DEMO login (accounts below, shown on the login page). It shows how access control
will look; it is not real security (passwords are in this file, sessions live in memory).

Run from the project root:
    .venv\\Scripts\\python -m dashboard.server
then open http://127.0.0.1:8050 in the browser.
"""

import argparse
import hmac
import json
import secrets
import subprocess
import threading
from collections import OrderedDict
import time
from datetime import datetime, timezone
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from src.ai.data import measure_features
from src.ai.model import RadarCNN
from src.ai.physics import SPEED_LIMITS, apply_speed_limits, decode_speed
from src.dataset.generate import MAX_CELL_ERROR, spectrogram_to_image
from src.processing.measurements import doppler_spread_ms, flash_rate_hz, radial_velocity_report
from src.processing.processing import target_contrast_db, process
from src.simulator.radar_config import SPEED_OF_LIGHT
from src.simulator.simulator import RadarSimulator
from src.simulator.targets import TARGET_CLASSES, random_target

EMPTY = "none"               # API only: a scene with noise and clutter but no target (false-alarm test)
MYSTERY = "mystery"          # the server picks the type and hides it until /api/reveal
# Mystery scans: values that give the type away are kept on the server until Reveal too
# (the fingerprint, AI answer, detection strength, Doppler spread and flash rate are sent: they are what is judged)
MYSTERY_HIDDEN = ("range_km", "speed_ms", "rcs_m2", "reasons", "physics_note", "probs_ai")
MYSTERY_HIDDEN_REPORT = ("elevation_deg", "range_km", "radial_velocity_ms", "radial_status", "radial_folded_ms",
                         "range_rate_ms", "track_speed_ms", "rcs_m2", "rcs_dbsm")
APP_VERSION = "0.4"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "outputs" / "models" / "abhijna_v1.pt"     # = radar_both_md (both + modality dropout)
EXTRA_PAGES = {                                   # static pages linked from the header (login required)
    "/slides": PROJECT_ROOT / "docs" / "ABHIJNA_end_to_end.html",   # end-to-end overview deck
    "/samples": HERE / "samples.html",                              # built by scripts/build_samples_page.py
}
UNSURE_BELOW = 0.70          # below this confidence the dashboard answers "NOT SURE"
MAX_ATTEMPTS = 4             # the radar gets a few looks at the SAME target before reporting "no detection"
DETECT_NOTCH_HZ = 300.0      # same notch as processing.process: ignore clutter residue near 0 Hz
DETECT_MIN_CONTRAST_DB = 18.0   # a CFAR hit counts only if its range cell stands this far above the other
                                # cells at the same Doppler (processing.target_contrast_db). From
                                # outputs/detection_calibration.log: 240 empty scenes at all clutter levels,
                                # max 15.0 dB; weak (-5 dB) targets, median 29-34 dB.
                                # End-to-end: 0 of 300 empty scans reported (outputs/evaluate_dashboard.log).
N_SIGNAL_POINTS = 400        # samples of the raw / cleaned signal sent to the page
SIGNAL_START = 1500           # first pulse shown (the clutter filter needs a few hundred pulses to settle)

# Demo accounts (shown on the login page). user -> (password, display name, role)
DEMO_USERS = {
    "operator": ("Radar@123", "Radar Operator", "OPERATOR"),
    "commander": ("Command@123", "Duty Commander", "COMMANDER"),
}
SESSION_COOKIE = "abhijna_session"

PLAIN_NAMES = {"fighter": "Fighter jet", "helicopter": "Helicopter", "drone": "Drone", "bird": "Bird"}


def software_version() -> str:
    """APP_VERSION plus the git commit (and '-dirty' if there are uncommitted changes), for the report."""
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out = ""
    return f"{APP_VERSION} ({out})" if out else APP_VERSION


def detection_confirmed(res) -> bool:
    """Does the strongest range cell stand out enough to report a target? (no truth used)"""
    return (res.target_cell is not None and
            target_contrast_db(res.rd_power, res.doppler_axis, res.target_cell, DETECT_NOTCH_HZ) >= DETECT_MIN_CONTRAST_DB)


class Engine:
    """Loads the AI model once and runs one complete scan on request."""

    def __init__(self, model_path: Path):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        self.class_names = ckpt["class_names"]
        self.model = RadarCNN(n_classes=len(self.class_names), mode=ckpt["mode"])
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.model_name = model_path.stem
        self.software = software_version()
        self.lock = threading.Lock()          # one scan at a time (keeps the laptop responsive)

    def scan(self, target: str, snr_db: float, clutter: float, seed: int | None = None) -> dict:
        if target not in TARGET_CLASSES and target != EMPTY:
            raise ValueError(f"unknown target '{target}'")
        rng = np.random.default_rng(seed)
        sim = RadarSimulator(rng=rng)
        cfg = sim.cfg
        dr = SPEED_OF_LIGHT / (2 * cfg.sample_rate)
        cnr_db = 20.0 + 2.5 * float(np.clip(clutter, 0, 10))      # slider 0..10 -> 20..45 dB (training range)
        t0 = time.perf_counter()
        scan_time = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        # Bearing of the simulated target. The simulation is 1-D along the line of sight, so the
        # azimuth does not change the echo; it is a scenario value, drawn from its own generator.
        azimuth = float(np.random.default_rng(None if seed is None else seed + 1).uniform(0, 360))

        # 1. One target, up to MAX_ATTEMPTS looks at it (new noise each look). No truth is used here.
        tgt = random_target(target if target != EMPTY else "fighter", rng)
        body_snr = snr_db if target != EMPTY else -300.0              # EMPTY: the target echo is switched off
        spread = rng.uniform(0.1, 1.0)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            data = sim.simulate(tgt, snr_db=body_snr, cnr_db=cnr_db, clutter_spread=spread)
            res = process(data, detection_notch_hz=DETECT_NOTCH_HZ)
            if detection_confirmed(res):
                break
        else:
            return {"detected": False, "attempts": MAX_ATTEMPTS, "true_class": target,
                    "time_s": round(time.perf_counter() - t0, 2), "model": self.model_name, "software": self.software,
                    "report": {"scan_time_utc": scan_time, "azimuth_deg": round(azimuth, 1),
                               "snr_db": snr_db, "clutter_setting": clutter, "clutter_db": cnr_db,
                               "looks": MAX_ATTEMPTS}}

        # Truth, used only for scoring / the Reveal: was the accepted detection really the target?
        mid_range = tgt.range0 + tgt.radial_velocity * cfg.dwell_time / 2
        true_cell = int(round((mid_range - data.window_start) / dr))
        on_target = target != EMPTY and abs(res.target_cell - true_cell) <= MAX_CELL_ERROR

        # 2. Fingerprint image (exactly as in training) + tracker measurements (with realistic errors)
        image = spectrogram_to_image(res.spectrogram)
        feats = measure_features(tgt.speed, tgt.total_rcs, rng)
        x = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None]
        with torch.no_grad(), self.lock:
            probs_ai = torch.softmax(self.model(x, torch.from_numpy(feats)), dim=1).numpy()

        # 3. Physics check
        speed = float(decode_speed(feats)[0])
        rcs_m2 = float(10 ** (feats[0, 1] * 20 / 10))
        probs = apply_speed_limits(probs_ai, np.array([speed]), self.class_names)[0]
        probs_ai = probs_ai[0]
        best = int(np.argmax(probs))
        confidence = float(probs[best])
        ai_best = int(np.argmax(probs_ai))

        # 4. Signals for the screen: raw received signal and the cleaned signal at the target's range
        cell = res.target_cell
        seg = slice(SIGNAL_START, SIGNAL_START + N_SIGNAL_POINTS)     # skip the clutter filter's start-up
        raw = data.iq[seg, min(cell, data.iq.shape[1] - 1)].real
        clean = res.filtered[seg, cell].real
        norm = lambda s: (s / (np.max(np.abs(s)) + 1e-12)).round(3).tolist()

        # 5. Detection report: values MEASURED from the processed data (src.processing.measurements)
        range_m = float(res.range_axis[cell])
        flash = flash_rate_hz(res.spectrogram, res.spec_freqs, res.spec_times)
        radial = radial_velocity_report(res, cfg, speed, dr, DETECT_NOTCH_HZ)
        report = {
            "scan_time_utc": scan_time,
            "azimuth_deg": round(azimuth, 1),
            "elevation_deg": round(float(np.degrees(tgt.elevation)), 1) if target != EMPTY else None,
            "range_km": round(range_m / 1000, 2),
            **radial,          # radial_velocity_ms (None if the body was not seen), radial_status, radial_folded_ms, range_rate_ms
            "track_speed_ms": round(speed, 1),
            "rcs_m2": round(rcs_m2, 3),
            "rcs_dbsm": round(10 * np.log10(rcs_m2), 1),
            "snr_db": snr_db,                 # the slider setting (scenario), not a measurement
            "clutter_setting": clutter,
            "clutter_db": cnr_db,
            "contrast_db": round(target_contrast_db(res.rd_power, res.doppler_axis, cell, DETECT_NOTCH_HZ), 1),
            "looks": attempt,
            "doppler_spread_ms": round(doppler_spread_ms(res.spectrogram, res.spec_freqs, cfg.wavelength, cfg.prf), 1),
            "flash_rate_hz": None if flash is None else round(flash, 1),
        }

        return {
            "detected": True,
            "attempts": attempt,
            "on_target": bool(on_target),
            "true_class": target,
            "predicted": self.class_names[best] if confidence >= UNSURE_BELOW else "unknown",
            "most_likely": self.class_names[best],
            "confidence": round(confidence, 3),
            "class_names": self.class_names,
            "probs": [round(float(p), 4) for p in probs],
            "probs_ai": [round(float(p), 4) for p in probs_ai],
            "physics_changed": ai_best != best,
            "physics_note": self._physics_note(speed, probs_ai, probs),
            "range_km": report["range_km"],
            "speed_ms": round(speed, 1),
            "rcs_m2": round(rcs_m2, 3),
            "snr_db": snr_db,
            "fingerprint": image.tolist(),          # 128 x 128, 0..255 (rows = Doppler, cols = time)
            "raw_signal": norm(raw),
            "clean_signal": norm(clean),
            "reasons": self._reasons(best, confidence, speed, rcs_m2),
            "report": report,
            "model": self.model_name,
            "software": self.software,
            "time_s": round(time.perf_counter() - t0, 2),
        }

    def _physics_note(self, speed: float, before: np.ndarray, after: np.ndarray) -> str:
        removed = [self.class_names[c] for c in range(len(self.class_names))
                   if before[c] > 0.05 and after[c] < 0.5 * before[c]]
        if not removed:
            return f"Speed {speed:.0f} m/s is possible for the answer"
        return f"Ruled out {', '.join(PLAIN_NAMES[r].lower() for r in removed)}: impossible at {speed:.0f} m/s"

    def _reasons(self, best: int, confidence: float, speed: float, rcs: float) -> list[str]:
        """Plain-language facts behind the answer (only things that were really measured)."""
        name = PLAIN_NAMES[self.class_names[best]].lower()
        kmh = speed * 3.6
        size = ("very small (bird / small drone size)" if rcs < 0.1 else
                "medium" if rcs < 3 else "large")
        out = [f"Measured speed: {speed:.0f} m/s ({kmh:.0f} km/h)",
               f"Echo size: {rcs:.2g} m² — {size}",
               f"Fingerprint pattern is most similar to the {name} examples the AI learned"]
        lim = SPEED_LIMITS.get(self.class_names[best])
        if lim:
            vmin, vmax = lim
            out.append(f"Physics check: a {name} can fly at this speed"
                       + (f" (≥ {vmin:.0f} m/s)" if vmin else "") + (f" (≤ {vmax:.0f} m/s)" if vmax else ""))
        if confidence < UNSURE_BELOW:
            out.append(f"Confidence only {confidence:.0%}: the system reports NOT SURE")
        return out


def make_handler(engine: Engine):
    sessions: dict[str, str] = {}                # session token -> user name (in memory only)
    mystery: OrderedDict[str, dict] = OrderedDict()   # scan id -> {user, true_class, on_target} (newest 1000)

    class Handler(BaseHTTPRequestHandler):
        def _user(self) -> str | None:
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            token = cookie[SESSION_COOKIE].value if SESSION_COOKIE in cookie else None
            return sessions.get(token) if token else None

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(min(n, 10_000)) or b"{}")

        def _send(self, code: int, body: bytes, ctype: str, cookie: str | None = None):
            self.send_response(code)
            if cookie is not None:
                self.send_header("Set-Cookie", cookie)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict, cookie: str | None = None):
            self._send(code, json.dumps(obj).encode(), "application/json", cookie)

        def do_GET(self):
            user = self._user()
            if self.path in ("/", "/index.html", "/login"):
                page = "index.html" if user else "login.html"     # not logged in -> login page
                self._send(200, (HERE / page).read_bytes(), "text/html; charset=utf-8")
            elif self.path in EXTRA_PAGES:                          # slides and sample data (open in a new tab)
                page = EXTRA_PAGES[self.path] if user else HERE / "login.html"
                if not page.exists():
                    return self._send(404, b"page not available (see README)", "text/plain")
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                if not user:
                    return self._json(401, {"error": "login required"})
                name, role = DEMO_USERS[user][1:]
                self._json(200, {"model": engine.model_name, "classes": engine.class_names,
                                 "unsure_below": UNSURE_BELOW, "user": user, "name": name, "role": role})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/api/login":
                req = self._read_json()
                user, pw = str(req.get("username", "")).strip().lower(), str(req.get("password", ""))
                if user in DEMO_USERS and hmac.compare_digest(pw, DEMO_USERS[user][0]):
                    token = secrets.token_hex(16)
                    sessions[token] = user
                    return self._json(200, {"ok": True},
                                      f"{SESSION_COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/")
                return self._json(401, {"ok": False, "error": "Invalid username or password"})
            if self.path == "/api/logout":
                cookie = SimpleCookie(self.headers.get("Cookie", ""))
                if SESSION_COOKIE in cookie:
                    sessions.pop(cookie[SESSION_COOKIE].value, None)
                return self._json(200, {"ok": True}, f"{SESSION_COOKIE}=; Max-Age=0; Path=/")
            if self.path not in ("/api/scan", "/api/reveal"):
                return self._send(404, b"not found", "text/plain")
            user = self._user()
            if not user:
                return self._json(401, {"error": "login required"})
            try:
                req = self._read_json()
                if self.path == "/api/reveal":
                    entry = mystery.get(str(req.get("scan_id", "")))
                    if entry is None or entry["user"] != user:
                        return self._json(404, {"error": "unknown scan"})
                    mystery.pop(str(req["scan_id"]))
                    return self._json(200, {k: entry[k] for k in ("true_class", "on_target", "fields", "report")})
                target = str(req.get("target", "helicopter"))
                is_mystery = target == MYSTERY
                if is_mystery:
                    target = secrets.choice(list(TARGET_CLASSES))
                result = engine.scan(target, float(np.clip(float(req.get("snr_db", 10)), -5, 20)),
                                     float(np.clip(float(req.get("clutter", 5)), 0, 10)))
                result["mystery"] = is_mystery
                if is_mystery and result["detected"]:
                    # keep the truth on the server; a missed scan has no answer to judge, so it is shown at once
                    scan_id = secrets.token_hex(8)
                    mystery[scan_id] = {"user": user, "true_class": result.pop("true_class"),
                                        "on_target": result.pop("on_target"),
                                        "fields": {k: result.pop(k) for k in MYSTERY_HIDDEN},
                                        "report": {k: result["report"].pop(k) for k in MYSTERY_HIDDEN_REPORT}}
                    while len(mystery) > 1000:
                        mystery.popitem(last=False)
                    result["scan_id"] = scan_id
                self._json(200, result)
            except (ValueError, TypeError) as e:
                self._json(400, {"error": str(e)})

        def log_message(self, fmt, *args):            # one short line per request
            print(f"  {self.address_string()} {fmt % args}")

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Local demo dashboard")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--selftest", action="store_true", help="run one scan per target type and exit")
    args = parser.parse_args()

    engine = Engine(Path(args.model))
    if args.selftest:
        for t in TARGET_CLASSES:
            r = engine.scan(t, snr_db=10.0, clutter=5, seed=1)
            if r["detected"]:
                print(f"{t:<11} -> {r['predicted']:<11} {r['confidence']:.0%}  speed {r['speed_ms']} m/s  "
                      f"rcs {r['rcs_m2']} m2  ({r['time_s']} s, {r['attempts']} look(s))  | {r['physics_note']}")
            else:
                print(f"{t:<11} -> not detected after {r['attempts']} looks")
        return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    print(f"Model {engine.model_name} loaded. Dashboard: http://127.0.0.1:{args.port}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
