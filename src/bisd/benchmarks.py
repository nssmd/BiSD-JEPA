"""Readers for the public evaluation sets, in their official release layouts.

  imagenet/      torchvision ImageNet layout (train/, val/)
  stsb/          GLUE STS-B (sts-test.csv: genre, file, year, id, score, s1, s2)
  esc50/         ESC-50 master (audio/*.wav, meta/esc50.csv with fold, target)
  coco/          val2014 images + Karpathy split json (dataset_coco.json)
  flickr30k/     flickr30k-images/ + Karpathy split json (dataset_flickr30k.json)
  vggsound_test/ test clips: <id>.jpg (center frame) + <id>.wav
  audiocaps_test/ test.csv (audiocap_id, youtube_id, start_time, caption) + <youtube_id>.wav
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Split:
    x: list
    y: torch.Tensor


def _img_tf(size=224):
    from torchvision import transforms as T
    return T.Compose([T.Resize(256), T.CenterCrop(size), T.ToTensor(),
                      T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def _batches(items, load, bs=256):
    for i in range(0, len(items), bs):
        yield torch.stack([load(it) for it in items[i:i + bs]])


def _tok(texts, ctx=77):
    import open_clip
    return open_clip.get_tokenizer("ViT-B-16")(texts, context_length=ctx)


def _mel(path):
    from .data_real import _audio_views
    import torchaudio
    wav, sr = torchaudio.load(path)
    wav = torchaudio.functional.resample(wav, sr, 16000)
    return _audio_views({"sample_rate": 16000, "n_mels": 128})(wav)[0]


def imagenet(root):
    from torchvision.datasets import ImageFolder
    tf = _img_tf()
    out = []
    for split in ("train", "val"):
        ds = ImageFolder(Path(root) / split)
        paths = [p for p, _ in ds.samples]
        from PIL import Image
        out.append(Split(list(_batches(paths, lambda p: tf(Image.open(p).convert("RGB")))),
                         torch.tensor(ds.targets)))
    return out


def stsb(root):
    a, b, s = [], [], []
    with open(Path(root) / "sts-test.csv", encoding="utf8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            s.append(float(row[4]))
            a.append(row[5])
            b.append(row[6])
    return (_tok(a), _tok(b)), torch.tensor(s)


def esc50_5fold(feat_fn, probe_fn, root):
    rows = list(csv.DictReader(open(Path(root) / "meta" / "esc50.csv")))
    x = feat_fn(list(_batches([Path(root) / "audio" / r["filename"] for r in rows], _mel, 64)))
    y = torch.tensor([int(r["target"]) for r in rows])
    fold = torch.tensor([int(r["fold"]) for r in rows])
    accs = [probe_fn(x[fold != k], y[fold != k], x[fold == k], y[fold == k]) for k in range(1, 6)]
    return sum(accs) / 5


def _karpathy(root, name, img_dir, src, tgt):
    from PIL import Image
    data = json.load(open(Path(root) / name))["images"]
    test = [d for d in data if d["split"] == "test"]
    tf = _img_tf()
    imgs = [Path(root) / img_dir / d.get("filepath", "") / d["filename"] for d in test]
    caps = [d["sentences"][0]["raw"] for d in test]  # first caption per image, 1:1 retrieval
    img_loader = list(_batches(imgs, lambda p: tf(Image.open(p).convert("RGB"))))
    txt_loader = [t for t in _tok(caps).split(256)]
    loaders = {"V": img_loader, "T": txt_loader}
    return loaders[src], loaders[tgt]


def coco_pairs(root, src, tgt):
    return _karpathy(root, "dataset_coco.json", "", src, tgt)


def flickr_pairs(root, src, tgt):
    return _karpathy(root, "dataset_flickr30k.json", "flickr30k-images", src, tgt)


def vggsound_pairs(root):
    from PIL import Image
    ids = sorted(p.stem for p in Path(root).glob("*.wav"))
    tf = _img_tf()
    a = list(_batches([Path(root) / f"{i}.wav" for i in ids], _mel, 64))
    v = list(_batches([Path(root) / f"{i}.jpg" for i in ids], lambda p: tf(Image.open(p).convert("RGB"))))
    return a, v


def audiocaps_pairs(root):
    rows = list(csv.DictReader(open(Path(root) / "test.csv")))
    seen, caps, wavs = set(), [], []
    for r in rows:
        if r["youtube_id"] in seen or not (Path(root) / f"{r['youtube_id']}.wav").exists():
            continue
        seen.add(r["youtube_id"])
        caps.append(r["caption"])
        wavs.append(Path(root) / f"{r['youtube_id']}.wav")
    return [t for t in _tok(caps).split(256)], list(_batches(wavs, _mel, 64))
