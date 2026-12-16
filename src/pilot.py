"""Linear-Gaussian pilot (Appendix D, Table 7): methods x seeds on synthetic V/T/A data.

  python pilot.py --config configs/pilot_linear.yaml --seeds 10 --out runs/pilot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from evaluate import eval_synthetic
from train import load_cfg, train

METHODS = {
    "lejepa": "Unimodal LeJEPA",
    "joint_sigreg": "Joint-SIGReg",
    "sadl_cross": "Per-modality SIGReg + SADL (+cross)",
    "bisd": "BiSD-JEPA",
}


def summarize(results, modalities):
    rows = []
    for meth, runs in results.items():
        risk = mean(mean(r[f"probe_risk/{m}"] for m in modalities) for r in runs)
        sub = mean(mean(r[f"subspace_err/{m}"] for m in modalities) for r in runs)
        rk = mean(min(r[f"rankme_sh/{m}"] for m in modalities) for r in runs)
        col = sum(any(r[f"collapsed/{m}"] for m in modalities) for r in runs)
        rows.append((METHODS[meth], col, len(runs), sub, risk, rk))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot_linear.yaml")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--out", default="runs/pilot")
    ap.add_argument("--set", nargs="*")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    results = {}
    for meth in a.methods:
        results[meth] = []
        for seed in range(a.seeds):
            model, data = train(cfg, meth, Path(a.out) / f"{meth}_s{seed}", seed, log_every=10**9)
            results[meth].append(eval_synthetic(model, data))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "pilot_results.json").write_text(json.dumps(results, indent=1))
    mods = cfg["data"]["modalities"]
    print("\n| Method | Collapse | Subspace error | Probe risk (norm. MSE) | min shared RankMe |")
    print("|---|---|---|---|---|")
    for name, col, n, sub, risk, rk in summarize(results, mods):
        print(f"| {name} | {col}/{n} | {sub:.3f} | {risk:.3f} | {rk:.2f} |")


if __name__ == "__main__":
    main()
