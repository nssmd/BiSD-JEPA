import io, json, math, os, re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.io import wavfile
from scipy.signal import stft

BASE = Path("/mnt/data/zimo/bisd_jepa_exp/data")
OUT = BASE / "processed"
OUT.mkdir(parents=True, exist_ok=True)

CTX = 32
IMG_SIZE = 128
VOCAB_MAX = 8192

TEMPLATES = [
    "an audio recording of {c}",
    "the sound of {c} in the environment",
    "a clip featuring {c} noise",
    "listening to {c} outdoors or indoors",
    "clear acoustic sound of {c}",
]

def tokenize_str(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(s).lower())

def mel_filterbank(sr=22050, n_fft=1024, n_mels=64, fmin=50.0, fmax=10000.0):
    def hz_to_mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        if c > l:
            fb[i, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[i, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb

def wav_bytes_to_logmel(b: bytes, fb, target_frames=128) -> np.ndarray:
    sr, wav = wavfile.read(io.BytesIO(b))
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    peak = np.max(np.abs(wav))
    if peak > 0:
        wav = wav / peak
    # Downsample roughly by 2 if 44100 Hz -> 22050 Hz
    if sr >= 40000:
        wav = wav[::2]
        sr = sr // 2
    _, _, Z = stft(wav, fs=sr, nperseg=1024, noverlap=512, nfft=1024)
    mag = np.abs(Z) ** 2
    mel = np.log(fb @ mag + 1e-6)
    # Resize time axis to target_frames via linear interpolation
    F, T = mel.shape
    if T != target_frames:
        x_old = np.linspace(0, 1, T)
        x_new = np.linspace(0, 1, target_frames)
        out = np.empty((F, target_frames), dtype=np.float32)
        for f in range(F):
            out[f] = np.interp(x_new, x_old, mel[f])
        mel = out
    mel = (mel - mel.mean()) / (mel.std() + 1e-5)
    return mel.astype(np.float16)

def encode_text(s: str, stoi: dict[str, int], ctx=CTX) -> list[int]:
    toks = tokenize_str(s)[: ctx - 2]
    ids = [2] + [stoi.get(t, 1) for t in toks] + [3]
    if len(ids) < ctx:
        ids += [0] * (ctx - len(ids))
    return ids

print("Loading parquet tables...", flush=True)
f8_tr = pd.concat([
    pd.read_parquet(BASE / "flickr8k/train-0.parquet"),
    pd.read_parquet(BASE / "flickr8k/train-1.parquet"),
], ignore_index=True)
f8_va = pd.read_parquet(BASE / "flickr8k/val.parquet")
f8_te = pd.read_parquet(BASE / "flickr8k/test.parquet")

stsb_tr = pd.read_parquet(BASE / "stsb/train.parquet")
stsb_va = pd.read_parquet(BASE / "stsb/validation.parquet")
stsb_te = pd.read_parquet(BASE / "stsb/test.parquet")

esc = pd.concat([
    pd.read_parquet(BASE / "esc50/train-0.parquet"),
    pd.read_parquet(BASE / "esc50/train-1.parquet"),
], ignore_index=True)

print(f"Loaded Flickr8k ({len(f8_tr)}/{len(f8_va)}/{len(f8_te)}), STS-B ({len(stsb_tr)}/{len(stsb_va)}/{len(stsb_te)}), ESC-50 ({len(esc)})", flush=True)

# Build shared vocabulary strictly from training texts (no test leakage)
counter = Counter()
for df in (f8_tr,):
    for k in range(5):
        for s in df[f"caption_{k}"]:
            counter.update(tokenize_str(s))
for s in list(stsb_tr["sentence1"]) + list(stsb_tr["sentence2"]):
    counter.update(tokenize_str(s))
for cat in esc["category"].unique():
    c = cat.replace("_", " ")
    for tpl in TEMPLATES:
        counter.update(tokenize_str(tpl.format(c=c)))

itos = ["<pad>", "<unk>", "<bos>", "<eos>"] + [w for w, _ in counter.most_common(VOCAB_MAX - 4)]
stoi = {w: i for i, w in enumerate(itos)}
(OUT / "vocab.json").write_text(json.dumps({"itos": itos, "ctx": CTX}))
print(f"Vocab built: {len(itos)} tokens", flush=True)

def pack_flickr(df, name):
    N = len(df)
    imgs = torch.empty((N, 3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
    caps = torch.empty((N, 5, CTX), dtype=torch.int32)
    for i, row in df.iterrows():
        raw = row["image"]["bytes"]
        im = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
        imgs[i] = torch.from_numpy(arr.copy())
        for k in range(5):
            caps[i, k] = torch.tensor(encode_text(row[f"caption_{k}"], stoi), dtype=torch.int32)
        if (i + 1) % 2000 == 0:
            print(f"  flickr8k {name}: {i+1}/{N}", flush=True)
    torch.save({"images": imgs, "captions": caps}, OUT / f"flickr8k_{name}.pt")
    print(f"Saved flickr8k_{name}.pt: imgs {tuple(imgs.shape)}, caps {tuple(caps.shape)}", flush=True)

pack_flickr(f8_tr, "train")
pack_flickr(f8_va, "val")
pack_flickr(f8_te, "test")

def pack_stsb(df, name):
    s1 = torch.tensor([encode_text(s, stoi) for s in df["sentence1"]], dtype=torch.int32)
    s2 = torch.tensor([encode_text(s, stoi) for s in df["sentence2"]], dtype=torch.int32)
    sc = torch.tensor(df["score"].values, dtype=torch.float32)
    torch.save({"s1": s1, "s2": s2, "score": sc}, OUT / f"stsb_{name}.pt")

pack_stsb(stsb_tr, "train")
pack_stsb(stsb_va, "val")
pack_stsb(stsb_te, "test")
print("Saved STS-B splits", flush=True)

fb = mel_filterbank()
N = len(esc)
mels = torch.empty((N, 1, 64, 128), dtype=torch.float16)
caps = torch.empty((N, 5, CTX), dtype=torch.int32)
targets = torch.tensor(esc["target"].values, dtype=torch.int64)
folds = torch.tensor(esc["fold"].values, dtype=torch.int64)
for i, row in esc.iterrows():
    mels[i, 0] = torch.from_numpy(wav_bytes_to_logmel(row["audio"]["bytes"], fb))
    c = row["category"].replace("_", " ")
    for k, tpl in enumerate(TEMPLATES):
        caps[i, k] = torch.tensor(encode_text(tpl.format(c=c), stoi), dtype=torch.int32)
    if (i + 1) % 500 == 0:
        print(f"  esc50: {i+1}/{N}", flush=True)
torch.save({"mels": mels, "captions": caps, "targets": targets, "folds": folds}, OUT / "esc50.pt")
print("Saved esc50.pt! ALL PREPROCESSING DONE.", flush=True)
