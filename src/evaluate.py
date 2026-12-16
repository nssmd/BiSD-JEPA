"""Evaluate a pretrained checkpoint: unimodal probes, retrieval and geometry diagnostics.

On synthetic data this reports the quantities of Table 7 (probe risk, subspace
error, collapse, RankMe, shared/private orthogonality, cross-modal retrieval).
On real data it dispatches to bisd.eval_real (ImageNet-1K, STS-B, ESC-50,
AudioSet-20K probes; COCO / Flickr30k / VGGSound / AudioCaps retrieval).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bisd import metrics as M
from train import build, make_data


@torch.no_grad()
def eval_synthetic(model, data, n_train=2048, n_test=1024):
    model.eval()
    xtr, ytr, s_tr = data.eval_set(n_train, seed=11)
    xte, yte, s_te = data.eval_set(n_test, seed=12)
    res = {}
    feats = {}
    for m in data.modalities:
        htr, hte = model.encode(m, xtr[m]), model.encode(m, xte[m])
        o = model.project(m, hte)
        feats[m] = o
        res[f"probe_risk/{m}"] = M.ridge_probe_mse(htr, ytr[m], hte, yte[m])
        res[f"rankme/{m}"] = M.rankme(hte)
        res[f"rankme_sh/{m}"] = M.rankme(o["h_sh"])
        res[f"collapsed/{m}"] = int(M.collapsed(hte))
        res[f"subspace_err/{m}"] = M.subspace_error(o["h_sh"], s_te)
        if o["h_pr"] is not None:
            res[f"sp_cos/{m}"] = M.mean_principal_cos(o["h_sh"], o["h_pr"])
    for key in model.cross.keys():
        a, b = key.split("->")
        pred = model.cross[key](feats[a]["z_sh"] / feats[a]["z_sh"].pow(2).mean().sqrt())
        res[f"r1/{key}"] = M.retrieval_r1(pred, feats[b]["z_sh"])
    mods = data.modalities
    if len(mods) > 1:
        res["mknn/" + mods[0] + mods[1]] = M.mutual_knn(feats[mods[0]]["h"], feats[mods[1]]["h"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model, _ = build(ck["cfg"], ck["method"])
    model.load_state_dict(ck["model"])
    if ck["cfg"]["data"]["kind"] == "synthetic":
        res = eval_synthetic(model, make_data(ck["cfg"], ck["seed"]))
    else:
        from bisd.eval_real import evaluate_all
        res = evaluate_all(model, ck["cfg"])
    print(json.dumps({k: round(v, 4) for k, v in res.items()}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
