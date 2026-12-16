<div align="center">

# BiSD-JEPA

**Balancing Encoder Supply Against Cross-Modal Demand for Mutual-Enhancement Multimodal Representations and Embodied Tangent Grounding**

*Warm Pig Team*

[![Project Page](https://img.shields.io/badge/Project_Page-jepa--demo.argusbot.cn-7b90e1)](https://jepa-demo.argusbot.cn/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(35p)-ec6b14)](paper/bisd-jepa.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-080808)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-080808)](requirements.txt)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-ec6b14)](https://pytorch.org)

</div>

**BiSD-JEPA** is a heuristics-free, non-contrastive multimodal Joint-Embedding Predictive Architecture (no EMA teacher, no negative pairs) designed to prevent **cross-modal masking** and inverse-scaling collapse. **BiSD-Tangent-JEPA** applies the same geometry to closed-loop 3D robot manipulation by grounding frozen SigLIP language instructions as tangent vectors in the shared sensory state space—without hand-coded lexicons or polarity features.

- **Project Page & Rollout Videos:** https://jepa-demo.argusbot.cn/
- **Paper PDF (8-page main text + 27-page appendix):** [`paper/bisd-jepa.pdf`](paper/bisd-jepa.pdf)

---

## Core Idea

Extending heuristics-free unimodal JEPAs (LeJEPA, SADL) naively to multiple modalities causes negative transfer and dimensional collapse. We formalize this as **cross-modal masking** (Theorem 1 in [`paper/bisd-jepa.pdf`](paper/bisd-jepa.pdf)):

1. **BatchNorm scale gauge (§3, Thm. 1a):** Projector-side losses (prediction, SIGReg, VICReg) are invariant to arbitrarily ill-conditioned encoder rescalings, which weight decay and finite precision convert into rank loss.
2. **Pooled-isotropy vertex (§3, Thm. 1b):** Pooling isotropy across modalities yields an infimum vertex that cedes each shared channel to the least-noisy modality, starving noisier modalities.
3. **Shared-block blind spot (§3, Thm. 1c):** Intra-modal encoder supply readouts computed over full $H_m$ can be satisfied by private-block variance while the cross-modal shared block $H_m^{\mathrm{sh}}$ collapses.

**BiSD-JEPA (§4)** resolves all three by splitting every encoder output into decorrelated shared and private blocks ($H_m = [H_m^{\mathrm{sh}}, H_m^{\mathrm{pr}}]$ with $C_\perp$), applying scale-calibrated per-block SIGReg demand, and coupling every ordered modality pair $(m, n)$ with bidirectional cross-modal supply–demand hinges $\ell_S(Q_n^{\mathrm{sh}}, K_m^{\mathrm{sh}})$ read directly on $H_m^{\mathrm{sh}}$.

**BiSD-Tangent-JEPA (§4)** applies BiSD encoders to agent-view RGB ($V$), wrist RGB ($W$), and 8-DoF proprioception ($P$), while language ($L$) enters solely through a frozen SigLIP text tower (`google/siglip-base-patch16-224`, computed once per episode). A proprioception-anchored causal GRU queries SigLIP tokens (`PhaseAttn`), a lexicon-free rank-16 bilinear head predicts the latent tangent $\widehat{\Delta z}_t \in T_{z_t^{\mathrm{sh}}} \mathcal{M}_z$ (trained with a 40-way same-state tangent InfoNCE and 10% empty-prompt dropout), and an odd-symmetric translation decoder maps $(z_t^{\mathrm{full}}, \widehat{\Delta z}_t)$ to end-effector motion (`9.06M` trainable parameters, `4.64 ms/step`, trained in `3.9 min` on 1× RTX 5090 with 4 demonstrations per task).

---

## Architecture

<p align="center">
  <img src="assets/fig_teaser.png" alt="BiSD-JEPA Teaser Overview" width="100%" />
</p>

<p align="center">
  <img src="assets/fig_pipeline.png" alt="BiSD-JEPA and BiSD-Tangent-JEPA Pipeline" width="100%" />
</p>

---

## Measured Results

Every number below matches [`paper/bisd-jepa.pdf`](paper/bisd-jepa.pdf) and the JSON logs in [`results/`](results/).

### 1. Linear-Gaussian Pilot (Table 1, 10 seeds)

| Method | Risk V ↓ | Risk T ↓ | RankMe V ↑ | Shared RankMe V ↑ | RankMe T ↑ |
|---|---:|---:|---:|---:|---:|
| Unimodal LeJEPA | 0.757 ± 0.141 | 0.826 ± 0.108 | 8.23 ± 0.39 | 8.23 ± 0.39 | 8.28 ± 0.39 |
| Joint-SIGReg | 0.942 ± 0.057 | 0.950 ± 0.029 | 3.13 ± 0.30 | 3.13 ± 0.30 | 3.11 ± 0.43 |
| SADL + Cross | 0.929 ± 0.081 | 0.944 ± 0.029 | 2.47 ± 0.17 | 2.47 ± 0.17 | 2.49 ± 0.26 |
| **BiSD-JEPA (ours)** | **0.754 ± 0.153** | 0.827 ± 0.103 | 8.04 ± 0.54 | 5.73 ± 0.34 | 8.12 ± 0.41 |

### 2. Trimodal Vision–Text–Audio Benchmark (Table 2, 13 matched 14M models × 3 seeds)

CIFAR-100 and ESC-50: linear-probe top-1 (%). STS-B: Spearman $\rho \times 100$. `RM`: encoder RankMe. Sources: `results/main_s01.json`, `results/main_s2.json`.

| Method | CIFAR-100 | ESC-50 | STS-B ZS | STS-B Probe | I→T R@1 | RM V | RM T | RM A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unimodal LeJEPA (V / T / A) | 18.70 ± 0.36 | 31.25 ± 1.25 | 53.81 ± 0.96 | 57.29 ± 0.11 | – | 25.3 ± 1.5 | 73.9 ± 0.4 | 24.2 ± 2.6 |
| Unimodal SADL (V / T / A) | 19.89 ± 0.25 | 31.08 ± 4.13 | 55.64 ± 1.97 | 58.27 ± 2.63 | – | 92.0 ± 0.6 | 132.4 ± 2.5 | 109.7 ± 1.3 |
| Joint-VICReg | 7.83 ± 0.44 | 10.08 ± 1.28 | 14.88 ± 1.94 | 30.64 ± 3.67 | 0.10 ± 0.00 | 4.2 ± 0.1 | 7.1 ± 1.1 | 4.4 ± 0.1 |
| VL-JEPA (EMA) | 13.67 ± 0.25 | 14.92 ± 0.29 | 27.43 ± 3.59 | 45.73 ± 2.09 | 0.17 ± 0.15 | 7.8 ± 0.5 | 14.3 ± 1.7 | 3.5 ± 0.7 |
| Joint-SIGReg | 16.22 ± 0.17 | 27.00 ± 2.41 | 43.70 ± 1.93 | 49.15 ± 1.95 | 0.77 ± 0.12 | 8.5 ± 0.2 | 16.3 ± 3.3 | 25.9 ± 3.4 |
| SADL + Cross | 21.98 ± 0.19 | 42.50 ± 3.03 | 54.50 ± 2.82 | 56.68 ± 1.35 | 2.37 ± 0.12 | 97.9 ± 1.5 | 123.2 ± 0.7 | 114.1 ± 1.1 |
| AR-VLM (autoregressive) | 21.07 ± 0.40 | 44.50 ± 2.78 | 32.90 ± 3.85 | 45.77 ± 0.89 | 0.23 ± 0.15 | 29.0 ± 0.2 | 92.2 ± 3.4 | 63.5 ± 1.6 |
| CLIP (contrastive) | **26.82 ± 0.30** | **53.17 ± 0.80** | 57.69 ± 2.62 | 59.22 ± 2.55 | **3.77 ± 0.64** | 45.4 ± 1.0 | 116.4 ± 1.7 | 85.5 ± 0.6 |
| **BiSD-JEPA (ours)** | 22.85 ± 0.21 | 42.42 ± 0.38 | **58.39 ± 1.62** | **59.78 ± 1.97** | 1.83 ± 0.21 | **105.7 ± 0.2** | **134.8 ± 1.1** | **131.3 ± 1.1** |

- BiSD-JEPA is the only non-contrastive objective that improves all three modalities simultaneously over unimodal SADL (Vision `+2.96`, Audio `+11.34`, Text `+2.75`).
- Contrastive CLIP remains stronger on CIFAR-100, ESC-50, and image–text retrieval at this data scale, and BiSD-JEPA's STS-B margin over CLIP (`58.39` vs. `57.69`) is within one standard deviation.
- **World model + CEM planning** (PointMass, 5 seeds, `results/wm.json`): BiSD-JEPA **`33.2%`** vs. Joint-SIGReg `17.2%`, LeWorldModel `8.0%`, LeWM + SADL `7.2%`.

### 3. Model Scaling 3M → 90M (Figure 3 / Table 13, seed 0)

Visual RankMe (and STS-B zero-shot Spearman $\rho \times 100$ in parentheses). Source: `results/scaling.json`.

| Method | Tiny (3M) | Small (14M) | Medium (41M) | Base (90M) |
|---|---:|---:|---:|---:|
| **BiSD-JEPA (ours)** | **52.4** (**55.08**) | **106.0** (**58.65**) | **141.6** (**60.74**) | **167.0** (**59.44**) |
| CLIP | 34.6 (50.83) | 45.4 (55.42) | 37.7 (54.47) | 24.5 (53.94) |
| AR-VLM | 12.4 (28.59) | 28.8 (35.67) | 41.8 (33.18) | 38.3 (33.57) |
| Joint-SIGReg | 13.2 (43.31) | 8.6 (44.86) | 5.2 (39.50) | 5.1 (41.38) |

BiSD-JEPA's visual RankMe rises monotonically (`32.7×` Joint-SIGReg and `6.8×` CLIP at 90M), while Joint-SIGReg shows inverse scaling collapse and CLIP peaks at 14M.

### 4. Component Ablations (Table 3, 14M, 2 seeds)

Source: `results/ablation.json`.

| Variant | CIFAR-100 | ESC-50 | STS-B ZS | RM V | RM A |
|---|---:|---:|---:|---:|---:|
| **Full BiSD** | 22.68 ± 0.31 | 41.00 ± 0.71 | 56.70 ± 4.00 | 102.1 | 127.9 |
| w/o intra hinge | 22.16 ± 0.21 | 38.12 ± 3.00 | 56.80 ± 0.86 | 67.6 | 99.4 |
| w/o cross hinge | 22.70 ± 0.19 | 39.88 ± 0.88 | 56.00 ± 1.30 | 90.1 | 120.4 |
| One-way T→A | 22.20 ± 0.42 | 39.00 ± 2.10 | 55.93 ± 2.00 | 90.3 | 129.2 |
| Cross supply on $H$ | 22.23 ± 0.23 | 37.38 ± 2.70 | 56.69 ± 3.80 | 104.5 | 131.2 |
| w/o split | 21.69 ± 0.83 | 36.38 ± 0.18 | 55.45 ± 3.40 | 118.7 | 147.2 |
| w/o decorrelation | 22.41 ± 0.16 | 38.50 ± 5.30 | 57.05 ± 1.70 | 100.0 | 124.6 |
| w/o calibration | 22.38 ± 0.42 | 43.88 ± 0.88 | 55.49 ± 1.20 | 112.4 | 130.3 |
| Pooled demand | 19.65 ± 0.21 | 34.88 ± 1.90 | 52.47 ± 0.98 | 60.5 | 101.3 |

### 5. Embodied LIBERO-40 Grounding & OOD Evaluation (Table 4)

All language policies share one frozen SigLIP text tower (`110.3M` params, no hand-coded lexical features) and 10% empty-prompt dropout; each policy is trained on 4 demonstrations per task (160 demos, 1 seed `s0`, 3,000 steps). Closed-loop MuJoCo evaluation runs 30 rollouts per suite (120 per policy, 600 total) on the **40 seen training tasks**. Goal instruction-swap runs 600 rollouts; Goal OOD runs 30 rollouts per shift. Sources: `results/v6_siglip/`, `results/v6_ood/`.

| Method | Trainable Params (M) | Spat. | Obj. | Goal | L-10 | **All (succ.)** | Swap Match | Swap / Null | L1 Para. | L2A Init. | Act. R@1 | Para. R@1 | Null $\Delta a$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Visual-Only JEPA | 6.41 | 3.3 | 20.0 | 3.3 | 13.3 | 10.0 (12) | 0.0 | 0.0 / 0.0 | 0.0 | 0.0 | – | – | 0.000 |
| Static Frame Align | 7.48 | 36.7 | 40.0 | 13.3 | 16.7 | 26.7 (32) | 13.3 | 0.0 / 0.0 | 10.0 | 23.3 | 11.2 | 13.6 | 0.409 |
| Tangent (Memoryless) | 8.91 | 53.3 | 46.7 | 50.0 | 16.7 | 41.7 (50) | 53.3 | 0.0 / 0.0 | 6.7 | 60.0 | 54.5 | 61.4 | 0.739 |
| Language BC (`lang_bc`) | 9.05 | 43.3 | 53.3 | 50.0 | **26.7** | 43.3 (52) | 40.0 | 0.0 / 0.0 | 26.7 | 50.0 | 20.2 | 35.9 | 0.698 |
| **BiSD-Tangent (ours)** | 9.06 | **60.0** | **60.0** | **73.3** | 20.0 | **53.3 (64)** | **70.0** | 0.0 / 0.0 | **60.0** | **63.3** | **57.0** | **66.9** | **0.809** |

#### Scope, Statistical Notes & Reported Null Results (§5.5, Limitations)

- **Seen-task margin:** Overall LIBERO-40 gain over `lang_bc` (`53.3%` vs. `43.3%`) is not statistically significant (Fisher exact $p = 0.16$) and comes primarily from LIBERO-Goal (`73.3%` vs. `50.0%`), while `lang_bc` leads on long-horizon LIBERO-10 (`26.7%` vs. `20.0%`).
- **Instruction dependence (Swap test):** On LIBERO-Goal, BiSD-Tangent achieves `70.0%` matched success vs. `40.0%` for `lang_bc` ($p = 0.04$), and `0.0%` under swapped (`0/60`) or empty (`0/30`) prompts.
- **L1 Unseen Paraphrases (same tasks, never-seen wording):** Rewording the 10 seen LIBERO-Goal instructions (e.g., *"turn on the stove"* → *"switch the stove on"*, same initial states `0–2`), BiSD-Tangent keeps **`60.0%`** (`18/30`) while `lang_bc` drops to **`26.7%`** (`8/30`, Fisher $p = 0.018$) and Memoryless Tangent drops to `6.7%`.
- **L2A Unseen Initial States (`20–22`):** `63.3%` vs. `50.0%` for `lang_bc` ($p = 0.43$).
- **L2B Lighting/Color Shift (null result):** Without color augmentation in training, all five policies score **`0.0%`** (`0/30`).
- **L3 Held-out Unseen Tasks (null result):** Retrained on 36 tasks with frozen SigLIP vision + text towers (`6.0M` trainable params), neither BiSD nor `lang_bc` solves any held-out Spatial, Object, Goal, or LIBERO-10 task zero-shot (**`0/20` each**).
- **Unseen Antonym Reversal (null result):** Frozen SigLIP maps antonyms to cosine `0.93–0.99` (`open`/`close`: `0.976`), and unseen antonym probes do not reverse motion (`0.5%` reversal vs. `4.2%` on control pairs).
- **Paired LIBERO-90 Open/Close & On/Off Study (App. L.2):** In the 6-task paired study (5 eps/task), the preregistered BiSD configuration (`63.3%`) trails `lang_bc` (`93.3%`); post-hoc re-tuning on the same 6 tasks reaches `73.3%` (`results/v6_siglip/mujoco_paired*.json`).

---

## Quickstart

```bash
git clone https://github.com/nssmd/BiSD-JEPA.git
cd BiSD-JEPA
pip install -r requirements.txt
cd src
python smoke_arch.py
```

The embodied control scripts additionally require [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and MuJoCo. Update the path constants (`DATA_DIR`, `OUT_DIR`, `CKPT_DIR`, `LIBERO_DIR`) at the top of the scripts (or pass CLI path flags) to point to your local dataset and output directories.

---

## Reproducing the Experiments

All commands run from `src/` on a single GPU (paper experiments were run on 1× RTX 5090 32 GB):

### 1. Pilot, Multimodal Suites & World Model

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

### 2. Embodied LIBERO-40, Instruction Swap, OOD (L1–L3) & Paired LIBERO-90

```bash
# Build frozen SigLIP text feature bank once
python run_libero_v6_siglip.py --build-bank-only

# Train all 5 policies (~3.9 min each on 1x RTX 5090; pass --null-drop 0.1 to match Table 4)
python run_libero_v6_siglip.py --mode visual_only --seeds 0
for m in static_align tangent_memoryless lang_bc bisd_v6; do
  python run_libero_v6_siglip.py --mode $m --seeds 0 --null-drop 0.1
done

# LIBERO-40 closed-loop MuJoCo evaluation (600 episodes) + Goal instruction-swap test (600 episodes)
MODES=visual_only,static_align,tangent_memoryless,lang_bc,bisd_v6
for suite in libero_spatial libero_object libero_goal libero_10; do
  python eval_libero_v6_mujoco.py --suite $suite --eps 3 --seed 0 --modes $MODES --out runs/$suite.json
done
python eval_libero_v6_mujoco.py --swap-test --eps 3 --seed 0 --modes $MODES --out runs/swap_goal.json

# Live MuJoCo OOD evaluation on LIBERO-Goal (L1 paraphrases, L2A unseen inits, L2B lighting shift)
for test in L1_paraphrase L2_unseen_init L2_visual_shift; do
  python eval_ood_L1_L2.py --test $test --eps 3 --seed 0 --modes $MODES --out runs/$test.json
done

# L3 leave-4-tasks-out zero-shot evaluation (frozen SigLIP vision + text)
for m in lang_bc_vt bisd_v7_vt; do
  python run_ood_L3_siglip_vt.py --stage train --mode $m --seed 0
done
python run_ood_L3_siglip_vt.py --stage eval --modes lang_bc_vt,bisd_v7_vt --eps 5 --seed 0 --out runs/L3_unseen_ood.json

# Paired LIBERO-90 open/close & on/off study (App. L.2)
python build_libero_paired_v6.py
python eval_libero_paired_mujoco.py --modes static_align,lang_bc,bisd_v6 --eps 5 --seed 0 --out runs/mujoco_paired.json
```

---

## Repository Layout

```
.
├── paper/
│   └── bisd-jepa.pdf                # Full 35-page paper (8-page main text + appendix)
├── src/
│   ├── bisd/                        # Losses, SIGReg, readouts, encoders, metrics, datasets
│   ├── configs/                     # YAML configs (pilot, ViT-B, smoke tests)
│   ├── pilot.py  train.py  evaluate.py  smoke_arch.py
│   ├── prepare_real_data.py  run_real_vta.py  train_wm.py
│   ├── run_libero_v6_siglip.py      # BiSD-Tangent-JEPA + frozen SigLIP training & offline eval
│   ├── eval_libero_v6_mujoco.py     # LIBERO-40 closed-loop + Goal swap MuJoCo evaluation
│   ├── eval_ood_L1_L2.py            # Live MuJoCo L1 paraphrase & L2 init/lighting OOD evaluation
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
  title  = {BiSD-JEPA: Balancing Encoder Supply Against Cross-Modal Demand
            for Mutual-Enhancement Multimodal Representations and Embodied Tangent Grounding},
  author = {{Warm Pig Team}},
  year   = {2026},
  url    = {https://github.com/nssmd/BiSD-JEPA}
}
```

## License

Released under the [MIT License](LICENSE).
