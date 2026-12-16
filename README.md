<div align="center">

# BiSD-JEPA &amp; BiSD-Tangent-JEPA

**Bidirectional Spectral Decoupling &amp; Tangent-Bundle Grounding for Embodied Control**

[![Project Page](https://img.shields.io/badge/Project_Page-jepa--demo.argusbot.cn-7b90e1)](https://jepa-demo.argusbot.cn/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(35p)-ec6b14)](paper/bisd-jepa.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-080808)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-080808)](requirements.txt)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-ec6b14)](https://pytorch.org)

</div>

**BiSD-JEPA** is a non-contrastive multimodal JEPA that prevents cross-modal masking and inverse-scaling collapse by splitting each modality into decorrelated shared and private subspaces ($H_{\mathrm{sh}} \perp H_{\mathrm{pr}}$), applying per-block calibrated SIGReg demand, and coupling every ordered modality pair with bidirectional supply–demand hinges.

**BiSD-Tangent-JEPA** extends this geometry to closed-loop robot control: a frozen SigLIP text tower (`google/siglip-base-patch16-224`) feeds history-guided token attention and a low-rank bilinear tangent head in the shared state space, paired with an odd-symmetric translation decoder (`9.06M` trainable parameters, `4.64 ms/step`, trained in `3.9 min` on 1× RTX 5090 with 4 demonstrations per task).

- **Project Page & Rollout Videos:** https://jepa-demo.argusbot.cn/
- **Paper PDF:** [`paper/bisd-jepa.pdf`](paper/bisd-jepa.pdf)

---

## Highlights

- **Zero inverse-scaling collapse (3M → 90M):** Visual RankMe climbs monotonically from `52.4` to **`167.0`** (`32.7×` Joint-SIGReg's `5.1`, while CLIP drops to `24.5`).
- **Mutual enhancement across all three modalities (14M, 3 seeds):** Only non-contrastive method improving Vision (`+2.96`), Audio (`+11.34`), and Text (`+2.75`) over unimodal SADL, ranking **#1** on STS-B zero-shot (`58.39`).
- **Closed-loop LIBERO-40 (600 MuJoCo episodes):** **`53.3%`** overall (`64/120`, LIBERO-Goal **`73.3%`**) vs. `43.3%` capacity-matched `lang_bc`, `41.7%` Memoryless Tangent-JEPA, `26.7%` Static Align, and `10.0%` Visual-Only.
- **Instruction grounding & OOD generalization (LIBERO-Goal):**
  - **Instruction swap:** **`70.0%`** match vs. `40.0%` `lang_bc` ($p = 0.04$), and **`0.0%`** on swapped (`0/60`) and empty (`0/30`) prompts.
  - **Unseen paraphrased instructions (L1 OOD):** **`60.0%`** (`18/30`) vs. `26.7%` (`8/30`) for `lang_bc` (**`2.25×`**, Fisher $p = 0.018$) and `6.7%` for Memoryless Tangent-JEPA.
  - **Unseen initial states `20..22` (L2A OOD):** **`63.3%`** vs. `50.0%` for `lang_bc`.

---

## Architecture

```mermaid
flowchart LR
  subgraph Encoders
    V[Vision ViT] --> HV[H_V]
    A[Audio Encoder] --> HA[H_A]
    T[Text Encoder] --> HT[H_T]
  end
  HV --> SV[H_sh,V] & PV[H_pr,V]
  HA --> SA[H_sh,A] & PA[H_pr,A]
  HT --> ST[H_sh,T] & PT[H_pr,T]
  SV & PV & SA & PA & ST & PT --> R[Per-block Calibrated SIGReg]
  SV <-->|bidirectional supply hinge| ST
  SA <-->|bidirectional supply hinge| ST
  SV -. "C_perp decorrelation" .- PV
```

```
BiSD-Tangent-JEPA (src/run_libero_v6_siglip.py)

  agent RGB ─┐                         ┌─ z_sh,state ──┐
  wrist RGB ─┼─ ViTs + MLP ─ split ────┤               ├─ BilinearTangentHead ─► dz in T_z M_z
  proprio   ─┘                         └─ z_full       │                              │
  instruction ─ Frozen SigLIP ─ PhaseAttn ◄── History GRU (+ progress)                │
                                                                                      ▼
        xyz = ½ [ f(z_full, +dz) − f(z_full, −dz) ]   (odd-symmetric translation head)
        wrist rotation + gripper = g(z_full, dz, progress)
```

---

## Quickstart

```bash
git clone https://github.com/nssmd/BiSD-JEPA.git
cd BiSD-JEPA
pip install -r requirements.txt
cd src
python smoke_arch.py
```

The embodied control scripts additionally require [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and MuJoCo. Update the directory constants (`DATA_DIR`, `OUT_DIR`, `CKPT_DIR`, `LIBERO_DIR`) at the top of the scripts to point to your local dataset paths.

---

## Reproducing the Experiments

All commands run from `src/` on a single GPU (all experiments in the paper were run on 1× RTX 5090 32GB):

### 1. Multimodal Representation & World Model

```bash
# Linear-Gaussian pilot (4 methods x 10 seeds, CPU)
python pilot.py --config configs/pilot_linear.yaml --seeds 10 --out runs/pilot

# Multimodal suites (Flickr8k, ESC-50, STS-B, CIFAR-100)
python prepare_real_data.py
for s in sanity main ladder ablation scaling; do
  python run_real_vta.py --suite $s
done

# Point-mass world model + CEM planning (5 seeds)
for m in bisd joint_sigreg lewm lewm_sadl; do
  for seed in 0 1 2 3 4; do
    python train_wm.py --method $m --seed $seed
  done
done
```

### 2. Embodied LIBERO-40, Swap Test, Paired LIBERO-90 & OOD

```bash
# Build frozen SigLIP text feature bank once, then train all 5 policies (~3.9 min each on 1x RTX 5090)
python run_libero_v6_siglip.py --build-bank-only
for m in visual_only static_align tangent_memoryless lang_bc bisd_v6; do
  python run_libero_v6_siglip.py --mode $m --seeds 0
done

# LIBERO-40 closed-loop MuJoCo evaluation (600 episodes) + Goal instruction-swap test (600 episodes)
MODES=visual_only,static_align,tangent_memoryless,lang_bc,bisd_v6
for suite in libero_spatial libero_object libero_goal libero_10; do
  python eval_libero_v6_mujoco.py --suite $suite --eps 3 --seed 0 --modes $MODES --out runs/$suite.json
done
python eval_libero_v6_mujoco.py --swap-test --eps 3 --seed 0 --modes $MODES --out runs/swap_goal.json

# Live MuJoCo OOD evaluation (L1 unseen paraphrases, L2A unseen initial states, L2B color shift)
python eval_ood_L1_L2.py

# L3 leave-4-tasks-out evaluation with frozen SigLIP vision + text
python run_ood_L3_siglip_vt.py
```

---

## Measured Results

All numbers match the JSON logs in [`results/`](results/).

### LIBERO-40 Closed-Loop MuJoCo & LIBERO-Goal OOD (%)

| Policy | Params (M) | Spatial | Object | Goal | L-10 | **Overall** | Goal Swap Match | L1 Unseen Para. | L2A Unseen Init | Para. Act. R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BiSD-Tangent v6 (ours)** | 9.06 | **60.0** | **60.0** | **73.3** | 20.0 | **53.3** | **70.0** | **60.0** | **63.3** | **66.9** |
| `lang_bc` (matched) | 9.05 | 43.3 | 53.3 | 50.0 | **26.7** | 43.3 | 40.0 | 26.7 | 50.0 | 35.9 |
| Tangent-JEPA (memoryless) | 8.91 | 53.3 | 46.7 | 50.0 | 16.7 | 41.7 | 53.3 | 6.7 | 60.0 | 61.4 |
| Static Frame Align | 7.48 | 36.7 | 40.0 | 13.3 | 16.7 | 26.7 | 13.3 | 10.0 | 23.3 | 13.6 |
| Visual-Only JEPA | 6.41 | 3.3 | 20.0 | 3.3 | 13.3 | 10.0 | 0.0 | 0.0 | 0.0 | — |

Swapped prompts (`0/60`) and empty prompts (`0/30`) score `0.0%` across all five policies. Strong lighting/color shifts without visual augmentation (`L2B`) and leave-4-tasks-out zero-shot transfer (`L3`) score `0.0%` across all policies.

### Multimodal 14M (3 Seeds) & Scaling (3M → 90M Visual RankMe)

| Method | CIFAR-100 | ESC-50 | STS-B ZS | RankMe V (14M) | RankMe V (90M) |
|---|---:|---:|---:|---:|---:|
| **BiSD-JEPA (ours)** | 22.85 | 42.42 | **58.39** | **105.7** | **167.0** |
| CLIP | **26.82** | **53.17** | 57.69 | 45.5 | 24.5 |
| SADL + Cross | 21.98 | 42.50 | 54.50 | 97.9 | — |
| AR-VLM | 21.07 | 44.50 | 32.90 | 29.0 | 38.3 |
| Unimodal SADL | 19.89 | 31.08 | 55.64 | 92.0 | — |
| Joint-SIGReg | 16.22 | 27.00 | 43.70 | 8.5 | 5.1 |

**World model + CEM planning (5 seeds, `results/wm.json`):** BiSD-WM **`33.2%`** vs. Joint-SIGReg `17.2%`, LeWM `8.0%`, LeWM + SADL `7.2%`.

---

## Repository Layout

```
.
├── paper/
│   └── bisd-jepa.pdf                # Full 35-page paper (8-page main body + appendix)
├── src/
│   ├── bisd/                        # Losses, SIGReg, readouts, encoders, metrics
│   ├── configs/                     # YAML configs (pilot, ViT-B, smoke tests)
│   ├── pilot.py  train.py  evaluate.py  smoke_arch.py
│   ├── prepare_real_data.py  run_real_vta.py  train_wm.py
│   ├── run_libero_v6_siglip.py      # BiSD-Tangent-JEPA + frozen SigLIP training
│   ├── eval_libero_v6_mujoco.py     # LIBERO-40 closed-loop + Goal swap evaluation
│   ├── eval_ood_L1_L2.py            # Live MuJoCo L1/L2 OOD evaluation
│   ├── run_ood_L3_siglip_vt.py      # L3 leave-4-tasks-out SigLIP vision+text evaluation
│   └── build_libero_paired_v6.py  eval_libero_paired_mujoco.py
├── results/
│   ├── *.json                       # Pilot, multimodal (14M, ladder, ablation, scaling), WM
│   ├── v6_siglip/                   # LIBERO-40, swap test, paired LIBERO-90 logs
│   └── v6_ood/                      # L1 paraphrase, L2 init/color shift, L3 OOD logs
├── requirements.txt
└── LICENSE
```

---

## Citation

```bibtex
@misc{bisdjepa2026,
  title  = {BiSD-JEPA: Bidirectional Spectral Decoupling and
            Tangent-Bundle Grounding for Embodied Control},
  author = {{WarmPig Research}},
  year   = {2026},
  url    = {https://github.com/nssmd/BiSD-JEPA}
}
```

## License

Released under the [MIT License](LICENSE).
