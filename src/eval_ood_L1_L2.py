"""Level 1 (Unseen Language Paraphrase OOD) + Level 2 (Unseen Init Pose & Visual Perturbation OOD)
Live 3D MuJoCo Closed-Loop Evaluation for Zero-Hardcode v6_siglip Policies.

Tests all 5 apples-to-apples policies (visual_only, static_align, tangent_memoryless, lang_bc, bisd_v6) on:
  - L1_paraphrase: 10 LIBERO-Goal tasks with 10 NEVER-SEEN-IN-TRAINING paraphrased instructions (inits 0..2)
  - L2_unseen_init: 10 LIBERO-Goal tasks on held-out init states beyond index 20 (inits 20..22)
  - L2_visual_shift: 10 LIBERO-Goal tasks with unseen test-time lighting/color/contrast + sensor noise shift
"""
from __future__ import annotations
import argparse, collections, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/mnt/data/zimo/bisd_jepa_exp/code")
from eval_libero_v6_mujoco import LangBank, V6Policy, quat2axisangle, resize_96_tensor
from run_libero_v6_siglip import BANK_PATH, CKPT_DIR, EVAL_GOAL_PARAPHRASES, norm_prompt


def perturb_rgb(img_hwc: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return img_hwc
    x = img_hwc.astype(np.float32) / 255.0
    if mode == "light_color":
        # Strong unseen illumination & color-balance shift (darker warm tint + contrast drop + subtle grain)
        x = (x - 0.5) * 0.78 + 0.42
        x[..., 0] = x[..., 0] * 1.14
        x[..., 1] = x[..., 1] * 0.96
        x[..., 2] = x[..., 2] * 0.82
        rng = np.random.default_rng(12345)
        x = x + rng.normal(0.0, 0.02, size=x.shape).astype(np.float32)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def rollout(env, init_state, lang_tab, policy: V6Policy, max_steps=300, replan=5, vis_perturb="none"):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    hist_imgs, hist_sts = [], []
    plan = collections.deque()
    success, t = False, 0
    while t < max_steps:
        if not plan:
            img = perturb_rgb(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), vis_perturb)
            wimg = perturb_rgb(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), vis_perturb)
            img96 = resize_96_tensor(img)
            wimg96 = resize_96_tensor(wimg)
            st_raw = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
            st_norm = ((torch.from_numpy(st_raw) - policy.mu) / policy.sd).unsqueeze(0)
            hist_imgs.append(img96[0]); hist_sts.append(st_norm[0])
            chunk = policy.act(img96, wimg96, st_norm, hist_imgs, hist_sts, lang_tab)
            for k in range(replan):
                a = np.array(chunk[k], dtype=np.float64)
                a[:6] = np.clip(a[:6], -1.0, 1.0)
                a[6] = 1.0 if a[6] > 0.0 else -1.0
                plan.append(a)
        obs, _, done, _ = env.step(plan.popleft().tolist())
        t += 1
        if done or env.check_success():
            success = True
            break
    return success, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=["L1_paraphrase", "L2_unseen_init", "L2_visual_shift"])
    ap.add_argument("--modes", default="visual_only,static_align,tangent_memoryless,lang_bc,bisd_v6")
    ap.add_argument("--eps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = LangBank(BANK_PATH, device)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    policies = {m: V6Policy(CKPT_DIR / f"{m}_s{args.seed}.pt", device) for m in modes}

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    para_map = {norm_prompt(k): norm_prompt(v) for k, v in EVAL_GOAL_PARAPHRASES.items()}

    out = {"test": args.test, "episodes": [], "summary": {}}
    t0 = time.time()
    for tid in range(suite.n_tasks):
        task = suite.get_task(tid)
        orig_p = norm_prompt(task.language)
        use_p = para_map[orig_p] if args.test == "L1_paraphrase" else orig_p
        ltab = bank.table(use_p)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = suite.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
        env.seed(0)
        init_offset = 20 if args.test == "L2_unseen_init" else 0
        vis_p = "light_color" if args.test == "L2_visual_shift" else "none"
        for m in modes:
            ok = 0
            for ep in range(args.eps):
                idx = (init_offset + ep) % len(inits)
                succ, steps = rollout(env, inits[idx], ltab, policies[m], max_steps=300, replan=5, vis_perturb=vis_p)
                ok += int(succ)
                out["episodes"].append({
                    "tid": tid, "orig_prompt": orig_p, "eval_prompt": use_p,
                    "mode": m, "ep": ep, "init_idx": idx, "success": int(succ), "steps": steps,
                })
            print(f"[{args.test}] tid={tid} {m:18s}: {ok}/{args.eps} ({time.time()-t0:.0f}s)", flush=True)
        env.close()

    for m in modes:
        em = [e for e in out["episodes"] if e["mode"] == m]
        ok = sum(e["success"] for e in em)
        out["summary"][m] = {"ok": ok, "n": len(em), "sr": round(100.0 * ok / max(len(em), 1), 1)}
    print(f"=== {args.test} SUMMARY ===", json.dumps(out["summary"], indent=2), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
