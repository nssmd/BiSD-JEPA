"""Build merged zero-hardcode LIBERO-40 + 6 paired LIBERO-90 (open/close & turn on/off) cache.

Uses the exact same observation/action format as libero_240_96.pt:
  - 96x96 uint8 RGB (agentview & eye_in_hand, OpenGL [::-1, ::-1] flip)
  - 8-DoF proprioception [ee_pos(3), ee_ori_axisangle(3), gripper_states(2)]
  - 5x temporal subsampling (matching replan=5 deployment stride), 10-step 7-DoF action chunks
  - Strict per-task episode split: 40 LIBERO-40 tasks (4/1/1) + 6 paired LIBERO-90 tasks (10/1/1)
"""
from __future__ import annotations
import json
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F

BASE_PT = Path("/mnt/data/zimo/bisd_jepa_exp/data/processed/libero_240_96.pt")
PAIRED_DIR = Path("/mnt/data/zimo/bisd_jepa_exp/data/libero90_pairs/libero_90")
OUT_PT = Path("/mnt/data/zimo/bisd_jepa_exp/data/processed/libero_paired46_96.pt")

PAIRED_FILES = [
    "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet_demo.hdf5",
    "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet_demo.hdf5",
    "KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet_demo.hdf5",
    "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_demo.hdf5",
    "KITCHEN_SCENE3_turn_on_the_stove_demo.hdf5",
    "KITCHEN_SCENE8_turn_off_the_stove_demo.hdf5",
]


def norm_prompt(s: str) -> str:
    return " ".join(str(s).lower().replace("_", " ").split())


def resize_96(arr_thwc: np.ndarray) -> torch.Tensor:
    # OpenGL flip [::-1, ::-1] matching eval_libero_v6_mujoco.py
    flipped = np.ascontiguousarray(arr_thwc[:, ::-1, ::-1, :])
    t = torch.from_numpy(flipped).permute(0, 3, 1, 2).float()
    return F.interpolate(t, size=(96, 96), mode="bilinear", align_corners=False).clamp(0, 255).to(torch.uint8)


def extract_hdf5_demos(hdf5_path: Path, n_train: int = 10, n_val: int = 1, n_test: int = 1,
                       subsample: int = 5, chunk: int = 10, tau: int = 4):
    eps = []
    with h5py.File(hdf5_path, "r") as f:
        pinfo = json.loads(f["data"].attrs["problem_info"])
        prompt = norm_prompt(pinfo["language_instruction"])
        demo_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))
        total_need = n_train + n_val + n_test
        for idx, dk in enumerate(demo_keys[:total_need]):
            g = f["data"][dk]
            obs = g["obs"]
            raw_act = np.asarray(g["actions"], dtype=np.float32)  # (T_raw, 7)
            raw_img = np.asarray(obs["agentview_rgb"], dtype=np.uint8)
            raw_wimg = np.asarray(obs["eye_in_hand_rgb"], dtype=np.uint8)
            ee = np.asarray(obs["ee_states"], dtype=np.float32)       # (T_raw, 6)
            gr = np.asarray(obs["gripper_states"], dtype=np.float32)  # (T_raw, 2)
            raw_st = np.concatenate([ee, gr], axis=-1)                # (T_raw, 8)
            T_raw = len(raw_act)
            idxs = list(range(0, T_raw, subsample))
            if len(idxs) <= tau + 1:
                continue
            img96 = resize_96(raw_img[idxs])
            wimg96 = resize_96(raw_wimg[idxs])
            st = torch.from_numpy(raw_st[idxs])
            chunks = []
            for t0 in idxs:
                c = np.zeros((chunk, 7), dtype=np.float32)
                for k in range(chunk):
                    c[k] = raw_act[min(t0 + k, T_raw - 1)]
                chunks.append(c)
            acts = torch.from_numpy(np.stack(chunks, 0))
            split = "train" if idx < n_train else ("val" if idx < n_train + n_val else "test")
            eps.append({
                "img": img96, "wimg": wimg96, "state": st, "actions": acts,
                "prompt": prompt, "long_h": False, "split": split,
            })
    return prompt, eps


def main():
    base = torch.load(BASE_PT, map_location="cpu", weights_only=False)
    ep_data = list(base["ep_data"])
    splits = {k: list(v) for k, v in base["splits"].items()}

    # Build normalized prompt -> task_id map from existing LIBERO-40 tasks
    prompts = []
    p2id = {}
    for e in ep_data:
        p = norm_prompt(e["prompt"])
        if p not in p2id:
            p2id[p] = len(prompts)
            prompts.append(p)
        e["prompt"] = p
        e["task_id"] = p2id[p]

    tau = 4
    added_eps = 0
    for fname in PAIRED_FILES:
        prompt, new_eps = extract_hdf5_demos(PAIRED_DIR / fname, n_train=10, n_val=1, n_test=1, subsample=5, chunk=10, tau=tau)
        if prompt not in p2id:
            p2id[prompt] = len(prompts)
            prompts.append(prompt)
        tid = p2id[prompt]
        for ne in new_eps:
            sp = ne.pop("split")
            ne["task_id"] = tid
            ep_idx = len(ep_data)
            ep_data.append(ne)
            T = len(ne["state"])
            for t in range(0, T - tau):
                splits[sp].append((ep_idx, t))
            added_eps += 1
        print(f"Added {len(new_eps)} eps (tid={tid:2d}): {prompt}", flush=True)

    tr_ep_ids = sorted(set(e for e, _ in splits["train"]))
    tr_states = torch.cat([ep_data[e]["state"] for e in tr_ep_ids], 0)
    state_mu = tr_states.mean(0)
    state_sd = tr_states.std(0).clamp(min=1e-4)

    torch.save({
        "ep_data": ep_data, "splits": splits,
        "state_mu": state_mu, "state_sd": state_sd,
    }, OUT_PT)
    print(f"SAVED {OUT_PT}: total_eps={len(ep_data)} (+{added_eps}) unique_prompts={len(prompts)} "
          f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}", flush=True)


if __name__ == "__main__":
    main()
