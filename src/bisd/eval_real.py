"""Downstream evaluation on public benchmarks (Tables 1-4, 6).

Unimodal (frozen encoder, linear probe on H):
  ImageNet-1K top-1, ESC-50 5-fold accuracy, AudioSet-20K mAP; STS-B Spearman (cosine, no tuning).
Cross-modal (zero-shot R@1, cosine between g_{m->n}(Z~_sh^m) and Z~_sh^n):
  COCO 5k, Flickr30k 1k, VGGSound A->V, AudioCaps T->A.
Dataset readers expect the standard public releases under the paths in the config's `eval` block.
"""
from __future__ import annotations

import torch

from . import metrics as M


@torch.no_grad()
def features(model, m, loader):
    hs, zs = [], []
    for x in loader:
        o = model.project(m, model.encode(m, x))
        hs.append(o["h"])
        zs.append(o["z_sh"] / o["z_sh"].pow(2).mean().sqrt())
    return torch.cat(hs), torch.cat(zs)


def linear_probe_acc(h_tr, y_tr, h_te, y_te, epochs=100, lr=1e-3, wd=0.0):
    clf = torch.nn.Linear(h_tr.shape[1], int(y_tr.max()) + 1)
    bn = torch.nn.BatchNorm1d(h_tr.shape[1], affine=False)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        for idx in torch.randperm(len(h_tr)).split(1024):
            loss = torch.nn.functional.cross_entropy(clf(bn(h_tr[idx])), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    bn.eval()
    return float((clf(bn(h_te)).argmax(1) == y_te).float().mean())


def stsb_spearman(model, pairs, scores):
    """pairs: (ids_a, ids_b) token tensors; scores: gold similarity."""
    ha, _ = features(model, "T", [pairs[0]])
    hb, _ = features(model, "T", [pairs[1]])
    cos = torch.nn.functional.cosine_similarity(ha, hb)
    rank = lambda v: v.argsort().argsort().float()
    a, b = rank(cos), rank(scores)
    return float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))


def retrieval(model, src, tgt, loader_src, loader_tgt):
    _, zs = features(model, src, loader_src)
    _, zt = features(model, tgt, loader_tgt)
    return M.retrieval_r1(model.cross[f"{src}->{tgt}"](zs), zt)


def evaluate_all(model, cfg):
    """Runs every benchmark whose loader is available in bisd.benchmarks."""
    from . import benchmarks as B  # thin wrappers around torchvision / HF datasets readers
    model.eval()
    ev, res = cfg["eval"], {}
    tr, te = B.imagenet(ev["imagenet"])
    res["in1k_top1"] = linear_probe_acc(*features(model, "V", tr.x)[:1], tr.y, *features(model, "V", te.x)[:1], te.y)
    res["stsb_spearman"] = stsb_spearman(model, *B.stsb(ev["stsb"]))
    res["esc50_acc"] = B.esc50_5fold(lambda x: features(model, "A", x)[0], linear_probe_acc, ev["esc50"])
    for name, (src, tgt) in {"coco_i2t": ("V", "T"), "coco_t2i": ("T", "V")}.items():
        res[name] = retrieval(model, src, tgt, *B.coco_pairs(ev["coco"], src, tgt))
    for name, (src, tgt) in {"f30k_i2t": ("V", "T"), "f30k_t2i": ("T", "V")}.items():
        res[name] = retrieval(model, src, tgt, *B.flickr_pairs(ev["flickr30k"], src, tgt))
    res["vggsound_a2v"] = retrieval(model, "A", "V", *B.vggsound_pairs(ev["vggsound"]))
    res["audiocaps_t2a"] = retrieval(model, "T", "A", *B.audiocaps_pairs(ev["audiocaps"]))
    return res
