# ABHIJNA — Test Brief (scientist-level evaluation)

**Your role:** test this system the way a radar scientist would review it before trusting it.
Don't only check that the buttons work. Check whether the **physics and the answers make sense**,
try hard to break it, and write down anything that looks wrong.

---

## 1. What the system is

ABHIJNA identifies an air target from its radar echo. It knows 4 types:

| Type | What it is |
|---|---|
| Fighter jet | A jet aircraft |
| Helicopter | A main rotor and a tail rotor |
| Drone | A small multirotor |
| Bird | Flapping wings |

Each press of **SCAN** runs the whole chain live. Nothing is pre-recorded.

```
Radar simulator (raw I/Q)  ->  pulse compression  ->  clutter removal  ->  range-Doppler map
  ->  CFAR detection  ->  micro-Doppler spectrogram ("fingerprint")  ->  CNN (abhijna_v1)
  ->  physics speed check  ->  answer + confidence
```

**Be clear about this before you start: all targets in the dashboard are SIMULATED.**
Every scan creates a new random target of the selected type, with random size, speed, aspect, blade count, rotor rate, range and so on. No live radar is connected.

The AI is a small CNN of about 98k parameters. It has two inputs:
1. the micro-Doppler image (128×128);
2. two track measurements: speed and echo size (RCS).

---

## 2. Setup

```
git clone https://github.com/prasadazka/Defense_demo.git
cd Defense_demo
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m dashboard.server
```

Open **http://127.0.0.1:8050**. It needs no internet, no GPU, and no data download.

**Login accounts** (also listed under "Sample accounts" on the login page):

| Username | Password | Role |
|---|---|---|
| `operator` | `Radar@123` | Operator |
| `commander` | `Command@123` | Commander |

Both roles can do the same things at the moment.

---

## 3. Radar and target parameters

Use these to check whether what you see is physically plausible.

**Radar (simulated, X-band pulse-Doppler)**

| Parameter | Value |
|---|---|
| Carrier | 10 GHz (λ = 3 cm) |
| Bandwidth / range resolution | 5 MHz / 30 m (LFM chirp, 5 µs) |
| PRF | 30 kHz → unambiguous radial velocity ±225 m/s |
| Dwell | 0.2 s (6,000 pulses) → Doppler resolution 5 Hz |
| Range window | 1.5 km around the target (150 cells) |

**Targets (random ranges per scan)**

| Type | Speed | Range | Main features |
|---|---|---|---|
| Fighter | 100–500 m/s | 5–30 km | 1–2 engines, 20–40 compressor blades, 100–250 rev/s (JEM), body RCS 1–10 m² |
| Helicopter | 0–85 m/s | 2–20 km | 2–5 main blades, R 5–8 m, tip speed 180–215 m/s, tail rotor 2/4 blades |
| Drone | 0–30 m/s | 0.5–5 km | 4 rotors with 2–3 blades each, 80–160 rev/s, body RCS 0.005–0.05 m² |
| Bird | 5–25 m/s | 0.3–3 km | Wing 0.15–0.8 m, flap rate ≈ 1.5 / wing length (Hz) |

**What the controls do**

| Control | Effect |
|---|---|
| Signal strength slider | Sets the raw per-pulse SNR of the target body directly, from −5 to +20 dB. It is **not** computed from range and RCS. |
| Ground clutter slider | Sets the clutter-to-noise ratio, 20 to 45 dB. |
| Speed and echo size | Simulated tracker measurements: the true value plus realistic error (speed ±5 % or at least 2 m/s; RCS ±3 dB). There is no actual multi-scan tracker. |
| NOT SURE | Shown when the confidence is below 70 %. The system then reports NOT SURE instead of an answer. |
| Physics check | Vetoes impossible answers: fighter < 50 m/s, helicopter > 120 m/s, bird > 100 m/s. It uses the measurement error, so it is a soft rule. |

---

## 4. Test plan

Record every test in the table in section 7. Take screenshots of anything unexpected.

### A. Basic function

| ID | Test | Expected |
|---|---|---|
| A1 | Log in with a wrong password, then with a correct one | Wrong → "Invalid username or password". Correct → dashboard opens. |
| A2 | Sign out (click the user name, top right). Then try the dashboard URL again. | You are back on the login page. |
| A3 | Without logging in, send `POST http://127.0.0.1:8050/api/scan` (curl or Postman) | `401 login required` |
| A4 | Disconnect the network and run scans | Everything still works (fully offline). |

### B. Classification accuracy

| ID | Test | Expected (from offline evaluation) |
|---|---|---|
| B1 | Each type, signal **Strong** (≥ +10 dB), clutter Medium, **10 scans each** | ≥ 95 % correct, high confidence |
| B2 | Each type, signal **Medium** (0 to +5 dB), 10 scans each | Mostly correct |
| B3 | Each type, signal **Weak** (−5 to 0 dB), 10 scans each | Accuracy drops. Expect some "NOT SURE" and some "NO DETECTION", most often for birds (≈ 20–25 % not detected). Helicopters at 50–85 m/s may be confused with fighters. |
| B4 | Clutter **Open sky** vs **City / hills** at the same signal | Heavy clutter should not break strong targets. Watch for slow targets (bird, hovering drone or helicopter). |
| B5 | **Mystery target**, 20 scans at mixed settings. Decide before pressing "Reveal". | Note the AI's answer, your own answer from the fingerprint, and the truth. |

Reference numbers from offline tests on held-out simulated data:

| Test | Accuracy |
|---|---|
| All SNRs | 99.3 % |
| Weak signals only (−5 to 0 dB, 2,000 targets) | 97.0 % |

### C. Physics sanity checks (the scientist part)

| ID | Check | What to look for |
|---|---|---|
| C1 | **Helicopter fingerprint** | Vertical "blade flashes" at regular intervals. Flash rate should be N × rotor rate for an even blade count N (opposite blades flash together), and 2N × rotor rate for an odd count. Faint tail-rotor activity. |
| C2 | **Fighter fingerprint** | Strong body line plus steady horizontal JEM lines (engine blades). No flashes. |
| C3 | **Drone fingerprint** | Many thin, fast sidebands from the propellers around a weak body line. |
| C4 | **Bird fingerprint** | A slow wave (flapping), a few Hz. No fast rotating parts. |
| C5 | Body Doppler vs speed | The body line shows **radial** velocity. The "Speed" readout is **track** (total) speed. A target flying across the beam can show low Doppler but high speed. Is this consistent? |
| C6 | Fast fighters | Radial speeds above 225 m/s are **aliased** (folded) at this PRF. Does the fingerprint fold, and does the AI still answer correctly? |
| C7 | Echo size per type | Is the RCS shown plausible for each type? Compare with the table in section 3. |
| C8 | Physics check | Find scans where the badge says **"PHYSICS CHECK CORRECTED THE AI"**, usually at weak signals. Was the correction right? |
| C9 | Confidence honesty | When the AI is wrong, is its confidence low? A wrong answer with high confidence is the most serious failure. Note each one. |

### D. Robustness

| ID | Test | Expected |
|---|---|---|
| D1 | Click SCAN repeatedly and quickly | No crash. Each scan finishes before the next one starts. |
| D2 | Refresh the browser during a scan | The page recovers. You stay logged in. |
| D3 | Run 50+ scans over 20–30 minutes | No slowdown and no errors. Each scan takes ~0.5–1 s. |
| D4 | Different screen sizes (laptop, projector, 125 % / 150 % zoom) | No cut or overlapping elements. |

---

## 5. Questions a scientist should ask

Write down your opinion on each. These guide the next phase of work.

1. Are the target models realistic enough? The fighter is modelled as body points plus engine-blade lines. What important effects are missing?
2. There is only **one target per scan**, with no multipath, no weather clutter, no jamming, and no sea clutter. Which of these matters most for the real use?
3. What should happen with a target that is **none of the 4 types**, such as a transport aircraft or a missile? Today the system can only answer one of the 4, or NOT SURE.
4. Is 0.2 s of dwell realistic for the intended radar mode?
5. Is 70 % the right confidence threshold for answering "NOT SURE" in an operational setting?
6. Are the physics speed limits (fighter ≥ 50 m/s, helicopter ≤ 120 m/s) acceptable?
7. Would you trust this to tell a slow fighter (60–100 m/s, landing approach) from a fast helicopter?

---

## 6. Known limitations

These are known. Report them only if they behave worse than described here.

- **Simulated data only.** The dashboard model has not been tested on real radar recordings of these 4 types. Separate experiments on a public **real** 77 GHz dataset (KTH; drone / bird / human) reached 95.8 % on unseen flights. Those are different models and are **not** part of this dashboard.
- **The radar scope is illustrative.** The bearing of the target on the scope is random, and the received-signal panel shows the real part of one range cell over 400 pulses.
- **Signal strength is set directly** by the slider, not derived from range and RCS.
- **Speed and RCS are simulated measurements.** No multi-scan tracking is performed.
- **Only 4 classes.** There is no type-level identification yet (for example, which fighter type).
- **Model training.** The model was trained with one random seed. Confidence values are calibrated on simulated data only.
- **The login is a placeholder.** Accounts are fixed in the code. It is not real security.

---

## 7. Results sheet

| ID | Settings (type, signal, clutter) | Expected | Observed | Pass / Fail | Severity | Screenshot / notes |
|---|---|---|---|---|---|---|
| | | | | | | |

**Severity**

| Level | Meaning |
|---|---|
| Critical | Wrong answer with high confidence (≥ 90 %), a crash, or a login bypass |
| Major | Physically implausible fingerprint or readout. Wrong answer at strong signal. |
| Minor | UI or text issues, slowness, unclear wording |
| Question | Something the scientist doubts and wants explained |

**At the end, please send:**
1. The filled results sheet.
2. The session score shown on the dashboard (scans / correct / accuracy) for each test block.
3. Your answers to section 5.
4. Your overall verdict: would you show this to a radar expert? What must change first?
