"""Paired-shard loaders for CC3M/CC12M (image-text), VGGSound (image-audio) and
AudioCaps (text-audio), in webdataset tar format.

Each shard sample holds the two modalities of its pair type:
  VT: {"jpg", "txt"}   VA: {"jpg", "wav"}   TA: {"txt", "wav"}
Requires: webdataset, torchvision, torchaudio, open_clip_torch (tokenizer).
"""
from __future__ import annotations

import itertools

import torch


def _image_views(size):
    from torchvision import transforms as T
    glob = T.Compose([T.RandomResizedCrop(size, scale=(0.3, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.4, 0.4, 0.2, 0.1), T.ToTensor(),
                      T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    return lambda img: [glob(img), glob(img)]


def _text_views(ctx):
    import open_clip
    tok = open_clip.get_tokenizer("ViT-B-16")

    def views(txt):
        ids = tok([txt], context_length=ctx)[0]
        out = []
        for _ in range(2):
            v = ids.clone()
            body = (v > 0) & (v < 49406)
            mask = body & (torch.rand(v.shape) < 0.15)
            v[mask] = 0
            out.append(v)
        return out
    return views


def _audio_views(cfg):
    import torchaudio
    mel = torchaudio.transforms.MelSpectrogram(cfg["sample_rate"], n_fft=400, hop_length=160,
                                               n_mels=cfg["n_mels"])
    fmask = torchaudio.transforms.FrequencyMasking(24)
    tmask = torchaudio.transforms.TimeMasking(96)
    frames = 1008

    def views(wav):
        x = (mel(wav.mean(0)) + 1e-6).log()[:, :frames]
        x = torch.nn.functional.pad(x, (0, frames - x.shape[1]))[None]
        x = (x - x.mean()) / (x.std() + 1e-5)
        return [tmask(fmask(x * (1 + 0.1 * torch.randn(1)))) for _ in range(2)]
    return views


class PairedShardLoader:
    """Round-robin over pair types; `batch(n, pair_types)` returns {pair_type: {m: [v1, v2]}}."""

    KEYS = {"V": "jpg", "T": "txt", "A": "wav"}

    def __init__(self, cfg):
        import webdataset as wds
        self.views = {"V": _image_views(cfg.get("image_size", 224)),
                      "T": _text_views(cfg.get("text_ctx", 77)),
                      "A": _audio_views(cfg["audio"])}
        self.iters = {}
        for pt, urls in cfg["shards"].items():
            ds = (wds.WebDataset(urls, resampled=True, shardshuffle=True).shuffle(5000)
                  .decode("pil", wds.torch_audio).to_tuple(*[self.KEYS[m] for m in pt]))
            self.iters[pt] = iter(ds)
        self.modalities = cfg["modalities"]

    def batch(self, n, pair_types):
        out = {}
        per = max(1, n // len(pair_types))
        for pt in pair_types:
            samples = list(itertools.islice(self.iters[pt], per))
            sub = {}
            for j, m in enumerate(pt):
                vs = [self.views[m](s[j] if m != "A" else s[j][0]) for s in samples]
                sub[m] = [torch.stack([v[i] for v in vs]) for i in range(2)]
            out[pt] = sub
        return out
