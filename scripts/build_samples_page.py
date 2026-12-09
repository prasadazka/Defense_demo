"""
Build dashboard/samples.html: example rows of the SIMULATED training data and of the REAL
(KTH 77 GHz) data, each with the fingerprint image and the exact values the AI receives.

  Simulated : 12 rows from the dataset_v2 TEST split (never used for training), 3 per class
              (strong / medium / weak signal). AI = the dashboard model + physics check.
  Real      : 12 rows from the KTH strict TEST split (flights never seen in training).
              AI = the KTH model (image only; this data has no tracker speed or RCS).

The page is static (images embedded), so the dashboard serves it without the data files.

    .venv\\Scripts\\python -m scripts.build_samples_page
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.ai.data import load_h5, make_loaders, make_split
from src.ai.model import RadarCNN
from src.ai.physics import apply_speed_limits, decode_speed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "samples.html"
SIM_MODEL = ROOT / "outputs" / "models" / "abhijna_v1.pt"
KTH_MODEL = ROOT / "outputs" / "models" / "kth3_strict.pt"
UNSURE_BELOW = 0.70
NAMES = {"fighter": "Fighter jet", "helicopter": "Helicopter", "drone": "Drone", "bird": "Bird", "human": "Human"}
DRONE_MODELS = {"D1": "DJI Matrice 200", "D2": "DJI Mavic 2 Pro", "D3": "DJI Phantom 3", "D4": "Custom FPV",
                "D5": "Custom Tarot 680", "D6": "Syma X23W"}
STOPS = [(0, (8, 12, 6)), (.35, (30, 80, 30)), (.65, (110, 210, 100)), (.85, (224, 162, 58)), (1, (250, 245, 220))]


def colour(img: np.ndarray) -> str:
    """uint8 fingerprint -> PNG data URI with the dashboard colours, low Doppler at the bottom."""
    v = img[::-1].astype(np.float64) / 255.0
    xs = np.array([s[0] for s in STOPS])
    rgb = np.stack([np.interp(v, xs, [s[1][k] for s in STOPS]) for k in range(3)], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def load(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = RadarCNN(n_classes=len(ckpt["class_names"]), mode=ckpt["mode"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def answer(probs: np.ndarray, names: list[str]) -> tuple[str, float]:
    best = int(np.argmax(probs))
    conf = float(probs[best])
    return (NAMES[names[best]] if conf >= UNSURE_BELOW else f"NOT SURE ({NAMES[names[best]]}?)"), conf


def simulated_rows() -> list[dict]:
    model, ckpt = load(SIM_MODEL)
    names = ckpt["class_names"]
    loaders, ds, split = make_loaders(Path(ckpt["dataset"]), seed=ckpt.get("seed", 42), split_mode="random")
    test = split["test"]
    feats = loaders["test"].dataset.fixed_features          # exactly what the AI receives for the test split
    m = ds.meta
    rows = []
    for c, name in enumerate(names):
        for lo, hi in ((12, 21), (2, 12), (-6, 2)):          # strong, medium, weak signal
            pos = next(j for j, i in enumerate(test) if ds.labels[i] == c and lo <= m["snr_db"][i] < hi)
            i, f = test[pos], feats[pos]
            with torch.no_grad():
                p = torch.softmax(model(torch.from_numpy(ds.images[i][None, None] / 255.0).float(),
                                        torch.from_numpy(f[None])), 1).numpy()
            p = apply_speed_limits(p, decode_speed(f[None]), names)[0]
            ans, conf = answer(p, names)
            rows.append({
                "sample": int(i), "image": colour(ds.images[i]), "actual": NAMES[name],
                "in_speed": round(float(decode_speed(f)), 1), "in_rcs_dbsm": round(float(f[1] * 20), 1),
                "enc_speed": round(float(f[0]), 4), "enc_rcs": round(float(f[1]), 4),
                "true_speed": round(float(m["speed"][i]), 1), "true_rcs": round(float(m["rcs"][i]), 4),
                "snr_db": round(float(m["snr_db"][i]), 1), "cnr_db": round(float(m["cnr_db"][i]), 1),
                "range_km": round(float(m["range_m"][i]) / 1000, 2), "radial": round(float(m["radial_velocity"][i]), 1),
                "aspect": round(float(m["aspect_deg"][i]), 0),
                "ai": ans, "conf": round(conf * 100), "ok": ans == NAMES[name],
            })
    return rows


def real_rows() -> list[dict]:
    model, ckpt = load(KTH_MODEL)
    names = ckpt["class_names"]
    ds = load_h5(ROOT / ckpt["dataset"])
    test = make_split(ds, ckpt["split_mode"], ckpt.get("seed", 42))["test"]
    sub = np.array([s.decode() for s in ds.meta["subclass"]])
    picks = []
    for want, n in (("drone", 4), ("bird", 4), ("human", 4)):
        c = names.index(want)
        cand = [i for i in test if ds.labels[i] == c and ds.meta["edge"][i] == 0]
        seen, chosen = set(), []
        for i in cand:                                      # one per sub-type first, then fill up
            if sub[i] not in seen:
                seen.add(sub[i]); chosen.append(i)
        rest = iter(i for i in cand[len(cand) // 2:] if i not in chosen)
        while len(chosen) < n:
            chosen.append(next(rest))
        picks += chosen[:n]
    rows = []
    for i in picks:
        with torch.no_grad():
            p = torch.softmax(model(torch.from_numpy(ds.images[i][None, None] / 255.0).float()), 1).numpy()[0]
        ans, conf = answer(p, names)
        actual = NAMES[names[ds.labels[i]]]
        rows.append({
            "sample": int(i), "image": colour(ds.images[i]), "actual": actual,
            "subtype": DRONE_MODELS.get(sub[i], sub[i].replace("_", " ")), "recording": int(ds.meta["measurement"][i]),
            "range_m": round(float(ds.meta["range_m"][i]), 1), "time_s": round(float(ds.meta["time_s"][i]), 2),
            "ai": ans, "conf": round(conf * 100), "ok": ans == actual,
        })
    return rows


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ABHIJNA — Sample data</title>
<style>
  :root { --bg:#15180f; --hdr:#1c2014; --panel:#22271a; --panel-2:#2a3020; --line:#3d4630; --line-2:#56623f;
    --text:#e6e2cf; --title:#f1ecd5; --muted:#a39f86; --accent:#e0a23a; --accent-d:#b67d1e; --ok:#8cc45a; --danger:#e0603a;
    --head:"Bahnschrift SemiBold Condensed","Bahnschrift","Arial Narrow",sans-serif; --mono:"Cascadia Mono",Consolas,monospace; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: repeating-linear-gradient(45deg, #ffffff05 0 2px, transparent 2px 9px), var(--bg); color: var(--text);
         font-family: "Segoe UI", sans-serif; }
  .stripe { height: 4px; background: linear-gradient(90deg, #ff9933 0 33.3%, #f6f3ea 33.3% 66.6%, #138808 66.6%); }
  header { display: flex; align-items: baseline; gap: 14px; padding: 14px 24px; background: var(--hdr); border-bottom: 1px solid var(--line); }
  header h1 { font: 600 22px var(--head); letter-spacing: .1em; color: var(--title); }
  header h1 em { font-style: normal; color: var(--accent); }
  header span { font: 600 11px var(--mono); letter-spacing: .2em; color: var(--muted); text-transform: uppercase; }
  main { padding: 18px 24px 30px; }
  .panel { background: linear-gradient(180deg, var(--panel), #1d2216); border: 1px solid var(--line); padding: 14px; margin-bottom: 18px; }
  h2 { font: 600 13px var(--head); letter-spacing: .2em; text-transform: uppercase; color: var(--title); margin-bottom: 6px;
       display: flex; align-items: center; gap: 10px; }
  h2 .n { background: var(--accent); color: #1a1405; font: 700 11px var(--mono); padding: 2px 6px; letter-spacing: 0; }
  h2 .right { margin-left: auto; }
  .note { font-size: 12.5px; color: var(--muted); line-height: 1.5; margin-bottom: 10px; max-width: 1200px; }
  .note b { color: var(--title); font-weight: 600; }
  .aikey { color: var(--accent); font-weight: 700; background: #e0a23a14; border-top: 2px solid var(--accent); padding: 0 4px; }
  .btn { background: none; border: 1px solid var(--accent); color: var(--accent); font: 600 10.5px var(--mono); letter-spacing: .12em;
         padding: 4px 10px; cursor: pointer; text-transform: uppercase; }
  .btn:hover { background: #e0a23a1c; }
  .tablewrap { overflow-x: auto; border: 1px solid var(--line); }
  table { width: 100%; border-collapse: collapse; font: 11.5px var(--mono); white-space: nowrap; }
  th { background: var(--panel-2); color: var(--muted); font: 600 9.5px var(--head); letter-spacing: .05em; text-transform: uppercase;
       text-align: right; padding: 6px 7px; border-bottom: 1px solid var(--line-2); white-space: normal; vertical-align: bottom; }
  th small { display: block; font: 500 9.5px var(--mono); letter-spacing: 0; text-transform: none; color: #7f7b66; }
  td { text-align: right; padding: 5px 7px; border-bottom: 1px dashed var(--line); vertical-align: middle; }
  th.l, td.l { text-align: left; }
  th.ai { color: var(--accent); background: #2a2414; box-shadow: inset 0 3px 0 var(--accent); }
  th.ai .tag { display: block; font: 700 8.5px var(--mono); letter-spacing: .1em; margin-bottom: 2px; }
  td.ai { font-weight: 700; color: var(--accent); background: #e0a23a14; }
  td.img { padding: 3px 6px; background: #e0a23a14; }
  td.img img { width: 96px; height: 96px; display: block; border: 1px solid var(--line-2); image-rendering: auto; }
  .y { color: var(--ok); } .x { color: var(--danger); } .q { color: var(--accent); }
  .dim { color: var(--muted); }
</style>
</head>
<body>
<div class="stripe"></div>
<header><h1>ABHI<em>JNA</em></h1><span>Sample data · what the AI sees</span></header>
<main>

<section class="panel">
  <h2><span class="n">A</span>Simulated X-band data (training dataset)<span class="right"><button class="btn" data-csv="sim">⇩ CSV</button></span></h2>
  <p class="note">12 rows from the <b>test split</b> of the simulated dataset (never used for training): 3 per target type, at strong, medium and weak signal.
    <span class="aikey">AI INPUT</span> = exactly what the AI receives: the <b>fingerprint</b> picture, and the <b>track speed</b> and <b>echo size</b> as the tracker would
    measure them (with realistic error). The two numbers are scaled before the network (<i>encoded</i> columns). The other columns are the simulation's truth, for checking.
    Pictures: colour added for viewing; the AI sees grey values 0–255. Up = speed of moving parts, right = time (0.2 s).</p>
  <div class="tablewrap"><table id="sim"></table></div>
</section>

<section class="panel">
  <h2><span class="n">B</span>Real radar data (KTH / SAAB, 77 GHz)<span class="right"><button class="btn" data-csv="real">⇩ CSV</button></span></h2>
  <p class="note">12 rows from the <b>test flights</b> of the public KTH / SAAB SIRS 1600 dataset (77 GHz FMCW, CC BY 4.0, Karlsson et al., IEEE Radar Conf. 2022):
    4 drones, 4 birds, 4 humans. These flights were never seen in training. Real recordings carry <b>no tracker speed or echo size</b>, so here the AI uses
    the <span class="aikey">AI INPUT</span> fingerprint only (a separate 3-class model: drone / bird / human). Pictures are 64 × 64, from 150 sweeps (≈ 9 ms).</p>
  <div class="tablewrap"><table id="real"></table></div>
</section>

</main>
<script>
const DATA = __DATA__;
const COLS = {
  sim: [["sample", "Sample", "", "l"], ["image", "Fingerprint", "128 × 128", "img"], ["in_speed", "Track speed", "m/s, measured", "ai"],
        ["in_rcs_dbsm", "Echo size", "dBsm, measured", "ai"], ["enc_speed", "Speed", "encoded", "ai"], ["enc_rcs", "Echo size", "encoded", "ai"],
        ["true_speed", "True speed", "m/s"], ["true_rcs", "True RCS", "m²"], ["snr_db", "Signal", "SNR dB"], ["cnr_db", "Clutter", "CNR dB"],
        ["range_km", "Range", "km"], ["radial", "Radial vel.", "m/s"], ["aspect", "Aspect", "deg"],
        ["ai", "AI answer", "", "l"], ["conf", "Confidence", "%"], ["actual", "Actual", "", "l"]],
  real: [["sample", "Sample", "", "l"], ["image", "Fingerprint", "64 × 64", "img"], ["subtype", "Sub-type", "", "l"],
         ["recording", "Recording", "ID"], ["range_m", "Range", "m"], ["time_s", "Time in rec.", "s"],
         ["ai", "AI answer", "", "l"], ["conf", "Confidence", "%"], ["actual", "Actual", "", "l"]],
};
for (const id of ["sim", "real"]) {
  const cols = COLS[id];
  const head = "<thead><tr>" + cols.map(([k, t, u, c]) => {
    const ai = c === "ai" || c === "img";
    return `<th class="${ai ? "ai" : ""} ${c === "l" || c === "img" ? "l" : ""}">${ai ? '<span class="tag">AI INPUT</span>' : ""}${t}${u ? `<small>${u}</small>` : ""}</th>`;
  }).join("") + "</tr></thead>";
  const body = DATA[id].map(r => "<tr>" + cols.map(([k, , , c]) => {
    if (k === "image") return `<td class="img"><img src="${r.image}" alt="fingerprint of sample ${r.sample}"></td>`;
    if (k === "actual") return `<td class="l">${r.ok ? '<span class="y">✔</span>' : r.ai.startsWith("NOT SURE") ? '<span class="q">?</span>' : '<span class="x">✖</span>'} ${r.actual}</td>`;
    if (k === "sample") return `<td class="l dim">${id === "sim" ? "SIM" : "KTH"}-${r.sample}</td>`;
    return `<td class="${c === "ai" ? "ai" : ""} ${c === "l" ? "l" : ""}">${r[k]}</td>`;
  }).join("") + "</tr>").join("");
  document.getElementById(id).innerHTML = head + "<tbody>" + body + "</tbody>";
}
document.querySelectorAll("[data-csv]").forEach(b => b.onclick = () => {
  const id = b.dataset.csv, cols = COLS[id].filter(c => c[0] !== "image");
  const esc = v => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
  const lines = [cols.map(c => c[1] + (c[2] ? ` (${c[2]})` : "")).join(","),
                 ...DATA[id].map(r => cols.map(c => esc(r[c[0]])).join(","))];
  const ascii = lines.join("\r\n").replace(/—/g, "-").replace(/²/g, "2").replace(/×/g, "x");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + ascii], { type: "text/csv;charset=utf-8" }));
  a.download = id === "sim" ? "abhijna_sample_simulated.csv" : "abhijna_sample_real_kth.csv";
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
</script>
</body>
</html>
"""


def main() -> None:
    data = {"sim": simulated_rows(), "real": real_rows()}
    OUT.write_text(PAGE.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    for k, rows in data.items():
        print(k, len(rows), "rows,", sum(r["ok"] for r in rows), "correct")
        for r in rows:
            print("  ", r["actual"], "->", r["ai"], f'{r["conf"]}%', r.get("snr_db", r.get("subtype")))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
