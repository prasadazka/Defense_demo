# ABHIJNA — Test Brief (scientist-level evaluation)

**Your role:** test this system the way a radar scientist would review it before trusting it.
Don't only check that the buttons work. Check whether the **physics and the answers make sense**,
try hard to break it, and write down anything that looks wrong.

**Changes since the first test round**
- Detection no longer uses the target's true position. Empty scenes are now rejected (0 false alarms in 300 empty scans, was 61 %), and repeat looks are at the **same** target.
- A detection that is not the real target is shown as **FALSE ALARM** after Reveal and counted as wrong.
- The tally now has a **Missed** box; missed scans appear in the history.
- New **Detection report** (panel 10) with Export CSV: the measured values behind every answer.
- Mystery mode hides range, speed, echo size and the reasons until Reveal.
- Corrected in this brief: fingerprint resolution (234 Hz, not 5 Hz) and the bird fingerprint (C4).

**Changes after the second test round**
- Mystery target is now blind end to end: the **server** picks the type and keeps it. The scan response, the
  session history and the Correct / Accuracy tally show nothing about the type until Reveal (or the next scan,
  which reveals the previous one). Accuracy counts revealed scans only. A missed mystery scan shows its type at once
  (there is no answer to judge).
- Radial velocity in the report is checked before it is shown:
  - **↻ unfolded**: Doppler readings fold above ±225 m/s. The fold is now chosen with the range rate (range
    migration over the 0.2 s dwell) among the folds the track speed allows, so fast fighters show their true
    approaching value instead of a folded positive one.
  - **not seen**: if the strongest line is a burst (propeller / blade) and not a steady body line, no value is given
    (the body is slower than ~4.5 m/s and hidden in the clutter notch, or too weak). Drones no longer show a
    propeller speed as their radial velocity.
  - ⚠ now allows for the tracker error: it appears only if |radial| > track speed + 3 × its error (max(2 m/s, 5 %)).
- "Signal" is labelled as a **scenario setting**, not a measurement. The report note now says exactly which
  values are measured, which come from the tracker and which are scenario settings.
- Blade flash: labelled "fastest clearly repeating flash" (main **or** tail rotor, or drone propellers). The
  periodicity threshold was raised (0.35 → 0.45): no false flash rates on fighters or birds in our check.
- Doppler spread: labelled "this look" and described as a lower bound on blade-tip speed.
- CSV: new columns `data` (simulated), `mystery`, `snr_set_db`, `clutter_setting_0_10`, `clutter_cnr_db`,
  `radial_status`, `doppler_reading_ms` (before unfolding), `range_rate_ms`, `false_alarm`, `ai_model`, `software`
  (version + git commit).
- **Not yet fixed** (next round): confident wrong answers at weak signal, and targets that are none of the 4 types.


**Changes after the third test round**
- Mystery scans now send **nothing** that gives the type away before Reveal: range, speed, echo size, elevation,
  radial velocity, range rate, the reasons, the physics note and the AI-only probabilities stay on the server and
  come with /api/reveal. Still sent (they are what is judged): fingerprint, signals, AI answer and probabilities,
  the physics badge, detection strength, Doppler spread and flash rate.
- "not seen" is used less: a line that is not steady (a flapping bird's body) now counts as the body when the range
  rate agrees with it (within 5 m/s + 20 %) and the tracker allows it. Birds with a correct value: 61 % → 80 %,
  with no more wrong values than before.
- CSV is plain ASCII after the UTF-8 BOM ("-" instead of "—"), so Excel on Windows shows it correctly.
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
| Dwell | 0.2 s (6,000 pulses) → Doppler resolution 5 Hz in the range-Doppler map (used for detection) |
| Fingerprint (STFT) | 128-pulse Hann window, hop 16 → frequency bins 234 Hz wide (≈ 3.5 m/s), time step 0.53 ms |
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
| Detection | The strongest CFAR range cell is accepted only if it stands at least 18 dB above the other range cells at the same Doppler (measured on empty scenes: highest value 15.1 dB). If not, the radar looks at the **same** target again with fresh noise, up to 4 looks, and then reports NO DETECTION. The truth is **not** used for this decision. |
| False alarm | If the accepted detection is not at the target's real range, the Reveal / truth line says **FALSE ALARM**, and the tally counts it as wrong. |
| NOT SURE | Shown when the confidence is below 70 %. The system then reports NOT SURE instead of an answer. |
| Physics check | Vetoes impossible answers: fighter < 50 m/s, helicopter > 120 m/s, bird > 100 m/s. It uses the measurement error, so it is a soft rule. |
| Detection report (panel 10) | One row per scan showing how the answer was reached. **Measured from the radar signal:** range (detected cell), radial velocity (steady body line, − = approaching, ↻ = unfolded, "not seen" = no body line), detection strength, Doppler spread and blade flash rate (from the fingerprint). **Simulated tracker:** track speed, echo size (dBsm and m²). **Scenario settings (not measured):** azimuth, elevation, signal and clutter sliders. "Export CSV" saves the table for Excel. In mystery mode the giveaway values stay hidden until Reveal. |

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
| A5 | **Empty scene** (no target). After logging in, send `POST /api/scan` with body `{"target": "none", "snr_db": 0, "clutter": 10}` many times (copy the session cookie from the browser) | Almost always `"detected": false`. Each `"detected": true` is a false alarm: note how often. |

### B. Classification accuracy

| ID | Test | Expected (from offline evaluation) |
|---|---|---|
| B1 | Each type, signal **Strong** (≥ +10 dB), clutter Medium, **10 scans each** | ≥ 95 % correct, high confidence |
| B2 | Each type, signal **Medium** (0 to +5 dB), 10 scans each | Mostly correct |
| B3 | Each type, signal **Weak** (−5 to 0 dB), 10 scans each | Accuracy drops, mostly for drones and helicopters at −5 dB. Expect some "NOT SURE" and some "NO DETECTION". Birds are missed in ≈ 25 % of scans **at every signal level**: see section 6. Helicopters at 50–90 m/s may be confused with fighters, and drones at 20–30 m/s with birds, sometimes with high confidence (known problem). |
| B4 | Clutter **Open sky** vs **City / hills** at the same signal | Heavy clutter should not break strong targets. Watch for slow targets (bird, hovering drone or helicopter). |
| B5 | **Mystery target**, 20 scans at mixed settings. Range, speed, echo size and the reasons stay **hidden until Reveal**, so only the fingerprint can be judged. Cover the AI decision panel and write your own answer first. | Note your answer, the AI's answer, and the truth. |

Reference numbers from offline tests on held-out simulated data (fingerprints of correctly located targets only, so detection is not included):

| Test | Accuracy |
|---|---|
| All SNRs | 99.3 % |
| Weak signals only (−5 to 0 dB, 2,000 targets) | 97.0 % |

End-to-end through the dashboard's own scan path (`scripts/evaluate_dashboard.py`, 60 scans per row, mixed clutter; log in `outputs/evaluate_dashboard.log`). Accuracy = correct / scans where a target was reported.

| Type | −5 dB: missed / accuracy / wrong ≥ 90 % | 0 dB | +10 dB |
|---|---|---|---|
| Fighter | 1 / 98.3 % / 0 | 0 / 100 % / 0 | 0 / 100 % / 0 |
| Helicopter | 2 / 89.7 % / 1 | 4 / 98.2 % / 0 | 1 / 100 % / 0 |
| Drone | 2 / 70.7 % / 3 | 0 / 93.3 % / 0 | 0 / 100 % / 0 |
| Bird | 15 / 95.6 % / 0 | 16 / 97.7 % / 0 | 15 / 100 % / 0 |
| Empty scene (no target) | 0 of 300 scans reported a target | | |

### C. Physics sanity checks (the scientist part)

| ID | Check | What to look for |
|---|---|---|
| C1 | **Helicopter fingerprint** | Vertical "blade flashes" at regular intervals. Flash rate should be N × rotor rate for an even blade count N (opposite blades flash together), and 2N × rotor rate for an odd count. Faint tail-rotor activity. |
| C2 | **Fighter fingerprint** | Strong body line plus steady horizontal JEM lines (engine blades). No flashes. |
| C3 | **Drone fingerprint** | Many thin, fast sidebands from the propellers around a weak body line. |
| C4 | **Bird fingerprint** | A narrow, slowly drifting body line with weak wing energy close to it. No fast rotating parts. The flap rate is 2–10 Hz, so in a 0.2 s look most birds complete **less than one flap**: you will usually see part of one wing beat, not a repeating wave. |
| C5 | Body Doppler vs speed | The body line shows **radial** velocity. The "Speed" readout is **track** (total) speed. A target flying across the beam can show low Doppler but high speed. Is this consistent? |
| C6 | Fast fighters | Radial speeds above 225 m/s are **aliased** (folded) at this PRF. Does the fingerprint fold, and does the AI still answer correctly? |
| C7 | Echo size per type | Is the RCS shown plausible for each type? Compare with the table in section 3. |
| C8 | Physics check | Find scans where the badge says **"PHYSICS CHECK CORRECTED THE AI"**, usually at weak signals. Was the correction right? |
| C9 | Confidence honesty | When the AI is wrong, is its confidence low? A wrong answer with high confidence is the most serious failure. Note each one. |
| C10 | **Detection report** | Is \|radial velocity\| ≤ track speed (within the tracker error)? Fighters are always approaching in this simulation: do they all show a negative radial velocity (↻ where unfolded)? Do hovering drones / helicopters show "not seen" rather than a propeller speed? Does the helicopter blade flash rate fit the main rotor (N or 2N × 3–7 rev/s, roughly 7–68 Hz) or the tail rotor (2 or 4 blades × 18–42 rev/s, roughly 36–170 Hz)? Is the Doppler spread at most the blade tip speed (180–215 m/s for a helicopter)? Export the CSV and check that it opens in Excel with the same values and the new columns. |

### D. Robustness

| ID | Test | Expected |
|---|---|---|
| D1 | Click SCAN repeatedly and quickly | No crash. Each scan finishes before the next one starts. |
| D2 | Refresh the browser during a scan | The page recovers. You stay logged in. |
| D3 | Run 50+ scans over 20–30 minutes | No slowdown and no errors. Each scan takes ~0.5–1 s; up to ~4 s when the radar needs extra looks or reports NO DETECTION. |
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
- **Azimuth is a scenario value.** The simulation runs along the line of sight only, so the azimuth does not change the echo. The scope draws the target at that azimuth and at its measured range (outer ring = 30 km). The received-signal panel shows the real part of one range cell over 400 pulses.
- **Detection report measurements are not perfect.** Check against the simulated truth (`python -m src.processing.measurements`: 60 scans per type, SNR −5 / 0 / +10 dB, dashboard clutter). Radial velocity, compared with the TRUE (unfolded) value:

  | Type | Correct within 3 m/s | Wrong value shown | "not seen" |
  |---|---|---|---|
  | Fighter | 92 % | 2 % | 7 % |
  | Helicopter | 74 % | 2 % | 24 % |
  | Drone | 62 % | 2 % | 37 % |
  | Bird | 80 % | 4 % | 17 % |

  "not seen" is chosen on purpose over a wrong value: it covers targets in the clutter notch (hovering drones and helicopters, birds across the beam) and some weak bodies. Blade flash: reported for 50 % of helicopters; 34 % match the main rotor and 10 % the tail rotor (within 10 %); none for fighters and birds; 32 % of drones (2-blade props; 3-blade props flash faster than 400 Hz). Doppler spread: median ratio to the true tip speed 0.98 (helicopter), 0.97 (drone), 1.12 (jet engine blades), 2.0 (bird: leakage near the body line; a bird's true spread is only a few m/s); 26 % of helicopters show less than half the tip speed because no strong blade flash happened in that 0.2 s look.
- **Signal strength is set directly** by the slider, not derived from range and RCS.
- **Small margin on empty scenes.** The detection threshold is 18 dB. Our calibration saw empty scenes up to 15.0 dB; the round-2 tester saw up to 16.2 dB in 2,400 looks. No false alarm so far, but the margin is under 2 dB at heavy clutter.
- **Birds flying across the beam are not detected.** The clutter filter removes everything with radial speed below about 4.5 m/s (300 Hz). In a check of 80 birds, those slower than this radial speed were detected 17 % of the time and all others 100 %. This is the radar's blind zone, not a random miss, so repeat looks at the same bird do not help.
- **Confident wrong answers at weak signal** still occur (helicopter → fighter, drone → bird). A fix (confidence calibration and slower fighters in training) is planned for the next round.
- **Speed and RCS are simulated measurements.** No multi-scan tracking is performed. They come from the true target even when the detection is a false alarm.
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
2. The session score shown on the dashboard (scans / correct / accuracy / missed) for each test block. Accuracy counts only scans where a target was reported. Missed scans are counted separately.
3. Your answers to section 5.
4. Your overall verdict: would you show this to a radar expert? What must change first?
