"""Live 3D MuJoCo closed-loop evaluation + HD512 paired Open/Close & Turn-On/Off video recorder
for zero-hardcode BiSD-Tangent-JEPA v6 (SigLIP) trained on LIBERO-40 + 6 paired LIBERO-90 tasks.
"""
from __future__ import annotations
import argparse, collections, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/mnt/data/zimo/bisd_jepa_exp/code")
from eval_libero_v6_mujoco import LangBank, V6Policy, quat2axisangle, resize_96_tensor

PAIRED_BDDLS = [
    ("open_top_drawer",     "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet"),
    ("close_top_drawer",    "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet"),
    ("open_bottom_drawer",  "KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet"),
    ("close_bottom_drawer", "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet"),
    ("turn_on_stove",       "KITCHEN_SCENE3_turn_on_the_stove"),
    ("turn_off_stove",      "KITCHEN_SCENE8_turn_off_the_stove"),
]


def rollout_env(env, init_state, lang_tab, policy: V6Policy, max_steps=260, replan=5, record=False):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    hist_imgs, hist_sts = [], []
    plan = collections.deque()
    frames = []
    success, t = False, 0
    while t < max_steps:
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        if not plan:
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
        if record and t % 2 == 0:
            frames.append(img.copy())
        obs, _, done, _ = env.step(plan.popleft().tolist())
        t += 1
        if done or env.check_success():
            success = True
            if record:
                img_end = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                for _ in range(18):
                    frames.append(img_end.copy())
            break
    return success, t, (np.stack(frames, 0) if record and frames else None)


def write_side_by_side(left_f: np.ndarray, right_f: np.ndarray, out_mp4: Path, fps: int = 20):
    n = max(len(left_f), len(right_f))
    H, W = left_f.shape[1], left_f.shape[2]
    div = 4
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W * 2 + div}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
        "-preset", "fast", "-movflags", "+faststart", str(out_mp4),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    bar = np.full((H, div, 3), 24, dtype=np.uint8)
    for i in range(n):
        fr = np.concatenate([left_f[min(i, len(left_f) - 1)], bar, right_f[min(i, len(right_f) - 1)]], axis=1)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(p.stderr.read().decode("utf-8", "ignore")[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, default="/mnt/data/zimo/bisd_jepa_exp/runs/libero_ckpts_v6_paired")
    ap.add_argument("--bank", type=str, default="/mnt/data/zimo/bisd_jepa_exp/runs/libero_ckpts_v6_paired/siglip_text_bank.pt")
    ap.add_argument("--modes", type=str, default="static_align,lang_bc,bisd_v6")
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="/mnt/data/zimo/bisd_jepa_exp/runs/real_results/libero_v6_paired/mujoco_paired.json")
    ap.add_argument("--record-videos", action="store_true")
    ap.add_argument("--video-dir", type=str, default="/mnt/data/zimo/bisd_jepa_exp/runs/videos")
    args = ap.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = LangBank(Path(args.bank), device)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    policies = {m: V6Policy(Path(args.ckpt_dir) / f"{m}_s{args.seed}.pt", device) for m in modes}

    suite = benchmark.get_benchmark_dict()["libero_90"]()
    name_to_tid = {}
    for tid in range(suite.n_tasks):
        t = suite.get_task(tid)
        name_to_tid[t.name] = tid

    results = {"episodes": [], "by_task": {}, "overall": {}}
    saved_frames = {}

    for tag, tname in PAIRED_BDDLS:
        tid = name_to_tid[tname]
        task = suite.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = suite.get_task_init_states(tid)
        cam = 512 if args.record_videos else 128
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=cam, camera_widths=cam)
        env.seed(0)
        ltab = bank.table(task.language)
        results["by_task"][tag] = {"task": task.language, "modes": {}}
        for m in modes:
            ok_cnt = 0
            for ep in range(args.eps):
                rec = (args.record_videos and m == "bisd_v6" and tag not in saved_frames)
                succ, steps, fr = rollout_env(env, inits[ep % len(inits)], ltab, policies[m], max_steps=260, replan=5, record=rec)
                ok_cnt += int(succ)
                results["episodes"].append({"tag": tag, "task": task.language, "mode": m, "ep": ep, "success": int(succ), "steps": steps})
                if rec and succ and fr is not None:
                    saved_frames[tag] = fr
                elif rec and ep == args.eps - 1 and tag not in saved_frames and fr is not None:
                    saved_frames[tag] = fr
            results["by_task"][tag]["modes"][m] = {"ok": ok_cnt, "n": args.eps, "sr": round(100.0 * ok_cnt / args.eps, 1)}
            print(f"  [{tag:20s}] {m:14s}: {ok_cnt}/{args.eps} ({100.0*ok_cnt/args.eps:5.1f}%)", flush=True)
        env.close()

    for m in modes:
        eps_m = [e for e in results["episodes"] if e["mode"] == m]
        ok = sum(e["success"] for e in eps_m)
        results["overall"][m] = {"ok": ok, "n": len(eps_m), "sr": round(100.0 * ok / max(len(eps_m), 1), 1)}
    print("\n=== PAIRED OPEN/CLOSE & ON/OFF OVERALL ===", json.dumps(results["overall"], indent=2), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))

    if args.record_videos:
        vdir = Path(args.video_dir); vdir.mkdir(parents=True, exist_ok=True)
        for out_name, l_tag, r_tag in [
            ("clip_v6_open_close_top.mp4", "open_top_drawer", "close_top_drawer"),
            ("clip_v6_open_close_bottom.mp4", "open_bottom_drawer", "close_bottom_drawer"),
            ("clip_v6_on_off_stove.mp4", "turn_on_stove", "turn_off_stove"),
        ]:
            if l_tag in saved_frames and r_tag in saved_frames:
                write_side_by_side(saved_frames[l_tag], saved_frames[r_tag], vdir / out_name)
                print(f"[VIDEO] wrote {vdir / out_name}", flush=True)


if __name__ == "__main__":
    main()
