"""
End-to-end check of the dashboard scan path (dashboard.server.Engine.scan), exactly as a
tester would use it, but many times:

  - empty scenes (target "none"): how often does the radar report a target that is not there?
  - each target type at a few signal strengths: missed, false-alarm locks, NOT SURE, correct,
    and wrong answers given with >= 90 % confidence.

    .venv\\Scripts\\python -m scripts.evaluate_dashboard --n 60 --empty 200
"""

import argparse
from pathlib import Path

import numpy as np

from dashboard.server import DEFAULT_MODEL, EMPTY, Engine
from src.simulator.targets import TARGET_CLASSES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--n", type=int, default=60, help="scans per (type, signal) group")
    ap.add_argument("--empty", type=int, default=200, help="scans of an empty scene")
    ap.add_argument("--snr", type=float, nargs="+", default=[-5.0, 0.0, 10.0])
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    engine = Engine(Path(args.model))
    seeds = iter(np.random.default_rng(args.seed).integers(0, 2**31, size=10**6))
    clutter = lambda: float(next(seeds) % 11)                     # slider 0..10, mixed

    reported = sum(engine.scan(EMPTY, -5.0, clutter(), seed=int(next(seeds)))["detected"] for _ in range(args.empty))
    if args.empty:
        print(f"EMPTY scene: target reported in {reported}/{args.empty} scans ({reported / args.empty:.1%})\n", flush=True)

    print(f"{'type':<11}{'signal':>7} {'missed':>7} {'false lock':>11} {'not sure':>9} {'correct':>8} "
          f"{'wrong':>6} {'wrong>=90%':>11}   accuracy*", flush=True)
    for name in TARGET_CLASSES:
        for snr in args.snr:
            c = dict(missed=0, false=0, unsure=0, ok=0, wrong=0, wrong90=0)
            for _ in range(args.n):
                r = engine.scan(name, snr, clutter(), seed=int(next(seeds)))
                if not r["detected"]:
                    c["missed"] += 1
                elif not r["on_target"]:
                    c["false"] += 1
                elif r["predicted"] == "unknown":
                    c["unsure"] += 1
                elif r["predicted"] == name:
                    c["ok"] += 1
                else:
                    c["wrong"] += 1
                    c["wrong90"] += r["confidence"] >= 0.9
            det = args.n - c["missed"]
            acc = c["ok"] / det if det else float("nan")
            print(f"{name:<11}{snr:>+7.0f} {c['missed']:>7} {c['false']:>11} {c['unsure']:>9} {c['ok']:>8} "
                  f"{c['wrong']:>6} {c['wrong90']:>11}   {acc:6.1%}", flush=True)
    print("\n* accuracy = correct / scans where a target was reported (the dashboard's 'Accuracy' tile)")


if __name__ == "__main__":
    main()
