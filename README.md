# Radar Target Recognition (ATR) – Demo

Recognise the target type (fighter jet, helicopter, drone, bird) from radar echo data using signal processing and AI.

This is a demonstrator built on **simulated radar data** and a **public real radar dataset**.

## Pipeline
```
Simulator (raw I/Q) -> Pulse Compression -> Clutter Removal -> Range-Doppler FFT
  -> CFAR Detection -> Micro-Doppler Spectrogram -> AI Classifier -> Physics speed check
```

## Demo dashboard
A local web dashboard (no internet needed). Every scan simulates a new random target and runs the full chain.
```
.venv\Scripts\python -m dashboard.server
```
Open http://127.0.0.1:8050. The demo accounts are shown on the login page.
Each scan adds a row to the **Detection report** (range, radial velocity, track speed, echo size in dBsm, detection strength, Doppler spread, blade flash rate, AI answer, physics check), which can be exported as CSV. The measured values come from `src/processing/measurements.py`.
The login is for demonstration only and is not real security.

## Results (honest summary)
| Experiment | Result |
|---|---|
| Simulated X-band, 4 classes (image + speed + RCS) | 98.3 % test accuracy, 99.3 % with the physics speed check |
| Simulated, weak signals only (−5..0 dB, 2,000 new targets) | 94.3 % → 97.0 % with modality dropout + physics check |
| Real radar data (KTH 77 GHz, drone / bird / human), unseen flights | 95.8 % test accuracy (93.5 % balanced) |
| Sim-to-real: trained on simulation only, tested on real data | 61.2 % balanced (random guessing = 33 %) |
| Sim-to-real: simulation pre-training + 1 real flight per type | 93.8 % vs 89.6 % without simulation |

Limitations:
- Every model was trained with one random seed.
- The 77 GHz simulator was calibrated once against real images, so the sim-to-real numbers may be slightly optimistic.
- The physics speed limits are typical public values and still need to be confirmed by domain experts.

## Folder structure
| Folder | Purpose |
|---|---|
| `src/simulator/` | Radar settings, target models, raw I/Q echo generation |
| `src/processing/` | Pulse compression, clutter filter, FFT, CFAR, spectrogram |
| `src/dataset/` | Dataset generation (simulated) and conversion of the public dataset |
| `src/ai/` | CNN model, training, evaluation, physics speed check |
| `dashboard/` | Local demo dashboard (server + pages) |
| `scripts/` | Runnable scripts (demos) |
| `data/` | Generated and downloaded data (not committed) |
| `outputs/` | Logs, figures and trained models (only the dashboard model is committed) |

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Re-create the data and models:
```
python -m src.dataset.generate --per-class 1000                       # simulated dataset
python -m src.ai.train --mode both --modality-dropout 0.4 --name abhijna_v1     # dashboard model
python -m src.ai.evaluate --model outputs/models/abhijna_v1.pt --physics
```

## Public dataset
Real radar data: KTH / SAAB SIRS 1600 77 GHz FMCW measurements of drones, birds and humans. The dataset is licensed CC BY 4.0.
- A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks", IEEE Radar Conference 2022.
- Download: https://zenodo.org/records/5511912

Convert it with:
```
python -m src.dataset.kth <path to data_SAAB_SIRS_77GHz_FMCW.mat>
```
