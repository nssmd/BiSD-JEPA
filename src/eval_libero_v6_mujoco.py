"""Live 3D MuJoCo closed-loop evaluation for LIBERO v6 (frozen-SigLIP) checkpoints.

Runs within env5000.sh (LIBERO OffScreenRenderEnv). Does NOT need `transformers`: language features
come from the precomputed `siglip_text_bank.pt` loaded with plain `torch.load`.

Two modes:
  1) Standard closed-loop eval:
       --suite libero_spatial|libero_object|libero_goal|libero_10 --eps 5 --seed 0 --modes ... --out ...
  2) LIBERO-Goal instruction-swap grounding test (--swap-test): all 10 libero_goal tasks share one
     tabletop scene. For each task j and each fixed init state:
       match    : prompt j                         -> sr_match
       swap+3/7 : prompts (j+3)%10 and (j+7)%10     -> sr_swap_target_j (success on ORIGINAL task j)
       null     : ""                               -> sr_null
     grounding_gap = sr_match - sr_swap_target_j ; null_gap = sr_match - sr_null

Helpers:
  --dump-prompts FILE   write every suite instruction (normalized) so the training env can add any
                        missing ones: run_libero_v6_siglip.py --build-bank-only --extra-prompts-file FILE
  --merge a.json,b.json merge sharded result files (same kind) and recompute the summary
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/data/zimo/bisd_jepa_exp/code")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_libero_v6_siglip import (BANK_PATH, CKPT_DIR, HIST_LEN, HIST_STRIDE, MODES, NULL_PROMPT,  # noqa: E402
                                  BiSDTangentJEPAv6, bank_lang_table, norm_prompt)

OUT_DIR = Path("/mnt/data/zimo/bisd_jepa_exp/runs/real_results/libero_v6_mujoco")
SUITES = {"libero_spatial": 260, "libero_object": 280, "libero_goal": 300, "libero_10": 420}
SWAP_OFFSETS = (3, 7)


def _libero():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    return benchmark, get_libero_path, OffScreenRenderEnv


def quat2axisangle(q):
    q = np.array(q, dtype=np.float64)
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = math.sqrt(max(1.0 - q[3] ** 2, 0.0))
    if math.isclose(den, 0.0, abs_tol=1e-8):
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * math.acos(q[3]) / den).astype(np.float32)


def resize_96_tensor(img_hwc_uint8: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(img_hwc_uint8)).permute(2, 0, 1).float().unsqueeze(0)
    return F.interpolate(t, size=(96, 96), mode="bilinear", align_corners=False).clamp(0, 255).to(torch.uint8)


class LangBank:
    """Prompt -> (seq, pool, valid) lookup from the precomputed SigLIP bank (no transformers)."""

    def __init__(self, path: Path, device):
        self.path, self.device = Path(path), device
        self.bank = torch.load(self.path, map_location="cpu", weights_only=True)
        self._cache = {}

    def missing(self, prompts):
        return [norm_prompt(p) for p in prompts if norm_prompt(p) not in self.bank]

    def table(self, prompt: str):
        k = norm_prompt(prompt)
        if k not in self._cache:
            self._cache[k] = bank_lang_table(self.bank, [k], self.device)
        return self._cache[k]


class V6Policy:
    def __init__(self, ckpt_path: Path, device):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.mode = ck["mode"]
        self.model = BiSDTangentJEPAv6(self.mode, **ck.get("model_cfg", {}))
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()
        self.device = device
        self.mu, self.sd = ck["state_mu"].float(), ck["state_sd"].float()
        hist = ck.get("hist", {"len": HIST_LEN, "stride": HIST_STRIDE})
        self.hist_len, self.hist_stride = int(hist["len"]), int(hist["stride"])
        self.idx0 = torch.zeros(1, dtype=torch.long, device=device)

    @torch.no_grad()
    def act(self, img96, wimg96, st_norm, hist_imgs, hist_sts, lang_tab) -> np.ndarray:
        img_h = st_h = None
        if self.model.use_history:
            L = len(hist_imgs)
            K, S = self.hist_len, self.hist_stride
            idxs = [max(0, L - 1 - (K - 1 - k) * S) for k in range(K)]
            img_h = torch.stack([hist_imgs[i] for i in idxs], 0).unsqueeze(0).to(self.device)
            st_h = torch.stack([hist_sts[i] for i in idxs], 0).unsqueeze(0).to(self.device)
        a = self.model.policy_step(img96.to(self.device), wimg96.to(self.device), st_norm.to(self.device),
                                   img_h, st_h, lang_tab, self.idx0)
        return a[0].float().cpu().numpy()


def rollout_one(env, init_state, lang_tab, policy: V6Policy, max_steps: int, replan: int = 5):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    hist_imgs, hist_sts = [], []
    plan = collections.deque()
    success, t = False, 0
    while t < max_steps:
        if not plan:
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            img96, wimg96 = resize_96_tensor(img), resize_96_tensor(wimg)
            st_raw = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                     obs["robot0_gripper_qpos"]]).astype(np.float32)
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
    return {"success": int(success), "steps": t}


def load_policies(modes, ckpt_dir: Path, seed: int, device):
    pols = {}
    for m in modes:
        p = ckpt_dir / f"{m}_s{seed}.pt"
        if not p.exists():
            raise FileNotFoundError(f"checkpoint not found: {p}")
        pols[m] = V6Policy(p, device)
        assert pols[m].mode == m, f"{p} contains mode={pols[m].mode}, expected {m}"
    return pols


def make_env(suite, tid, seed):
    _, get_libero_path, OffScreenRenderEnv = _libero()
    task = suite.get_task(tid)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(seed)
    return task, env


def _pct(xs):
    return round(float(np.mean(xs)) * 100.0, 2) if xs else None


def summarize(rows, kind):
    out = {}
    for m in dict.fromkeys(r["mode"] for r in rows):
        rm = [r for r in rows if r["mode"] == m]
        if kind == "standard":
            per_tid = {}
            for r in rm:
                per_tid.setdefault(str(r["tid"]), []).append(r["success"])
            out[m] = {"sr": _pct([r["success"] for r in rm]), "n": len(rm),
                      "per_tid": {k: _pct(v) for k, v in sorted(per_tid.items(), key=lambda kv: int(kv[0]))}}
            continue
        by_c = collections.defaultdict(list)
        per_tid = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rm:
            c = "swap" if r["condition"].startswith("swap") else r["condition"]
            by_c[c].append(r["success"])
            if r["condition"] != c:
                by_c[r["condition"]].append(r["success"])
            per_tid[str(r["tid"])][c].append(r["success"])
        s_match, s_swap, s_null = _pct(by_c["match"]), _pct(by_c["swap"]), _pct(by_c["null"])
        out[m] = {
            "sr_match": s_match, "sr_swap_target_j": s_swap, "sr_null": s_null,
            **{f"sr_swap_plus{o}": _pct(by_c[f"swap+{o}"]) for o in SWAP_OFFSETS},
            "grounding_gap": None if s_match is None or s_swap is None else round(s_match - s_swap, 2),
            "null_gap": None if s_match is None or s_null is None else round(s_match - s_null, 2),
            "n_match": len(by_c["match"]), "n_swap": len(by_c["swap"]), "n_null": len(by_c["null"]),
            "per_tid": {t: {k: _pct(v) for k, v in d.items()} for t, d in sorted(per_tid.items(), key=lambda kv: int(kv[0]))},
        }
    return out


def run_standard(args, modes, device):
    benchmark, _, _ = _libero()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    tids = [int(x) for x in args.tids.split(",")] if args.tids else list(range(suite.n_tasks))
    lb = LangBank(Path(args.bank), device)
    miss = lb.missing([suite.get_task(t).language for t in tids])
    if miss:
        raise SystemExit(f"[bank] {len(miss)} instructions missing from {args.bank}: {miss}\n"
                         "Run with --dump-prompts FILE here, then in the training env: "
                         "python3 run_libero_v6_siglip.py --build-bank-only --extra-prompts-file FILE")
    pols = load_policies(modes, Path(args.ckpt_dir), args.seed, device)
    max_steps = args.max_steps or SUITES[args.suite]
    rows, t0 = [], time.time()
    for tid in tids:
        task, env = make_env(suite, tid, args.seed)
        inits = suite.get_task_init_states(tid)
        lang_tab = lb.table(task.language)
        for m in modes:
            for ep in range(args.eps):
                r = rollout_one(env, inits[ep % len(inits)], lang_tab, pols[m], max_steps, args.replan)
                rows.append({"suite": args.suite, "tid": tid, "task": task.language, "mode": m, "ep": ep,
                             "condition": "match", "prompt": task.language, **r})
            print(f"  tid={tid} {m:20s} {sum(x['success'] for x in rows if x['tid'] == tid and x['mode'] == m)}"
                  f"/{args.eps} ({time.time() - t0:.0f}s)", flush=True)
        env.close()
    return {"kind": "standard", "suite": args.suite, "tids": tids, "seed": args.seed, "eps": args.eps,
            "max_steps": max_steps, "replan": args.replan, "episodes": rows}


def run_swap(args, modes, device):
    benchmark, _, _ = _libero()
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    n = suite.n_tasks
    tids = [int(x) for x in args.tids.split(",")] if args.tids else list(range(n))
    langs = [suite.get_task(j).language for j in range(n)]
    lb = LangBank(Path(args.bank), device)
    miss = lb.missing(langs + [NULL_PROMPT])
    if miss:
        raise SystemExit(f"[bank] {len(miss)} prompts missing from {args.bank}: {miss}\n"
                         "Rebuild the bank in the training env with --extra-prompts-file (see --dump-prompts).")
    pols = load_policies(modes, Path(args.ckpt_dir), args.seed, device)
    max_steps = args.max_steps or SUITES["libero_goal"]
    rows, t0 = [], time.time()
    for j in tids:
        task, env = make_env(suite, j, args.seed)
        inits = suite.get_task_init_states(j)
        conds = [("match", langs[j])] + [(f"swap+{o}", langs[(j + o) % n]) for o in SWAP_OFFSETS] + [("null", NULL_PROMPT)]
        for m in modes:
            for ep in range(args.eps):
                for cname, prompt in conds:  # same init state for every condition (paired comparison)
                    r = rollout_one(env, inits[ep % len(inits)], lb.table(prompt), pols[m], max_steps, args.replan)
                    rows.append({"suite": "libero_goal", "tid": j, "task": langs[j], "mode": m, "ep": ep,
                                 "condition": cname, "prompt": prompt, **r})
            done_m = [x for x in rows if x["tid"] == j and x["mode"] == m]
            msg = " ".join(f"{c}={sum(x['success'] for x in done_m if x['condition'] == c)}/{args.eps}" for c, _ in conds)
            print(f"  [swap] tid={j} {m:20s} {msg} ({time.time() - t0:.0f}s)", flush=True)
        env.close()
    return {"kind": "swap", "suite": "libero_goal", "tids": tids, "seed": args.seed, "eps": args.eps,
            "swap_offsets": list(SWAP_OFFSETS), "max_steps": max_steps, "replan": args.replan, "episodes": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=str, default="", choices=[""] + list(SUITES))
    ap.add_argument("--swap-test", action="store_true")
    ap.add_argument("--tids", type=str, default="", help="comma list; default = all tasks of the suite")
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="checkpoint seed ({mode}_s{seed}.pt) and env seed")
    ap.add_argument("--modes", type=str, default=",".join(MODES))
    ap.add_argument("--ckpt_dir", type=str, default=str(CKPT_DIR))
    ap.add_argument("--bank", type=str, default=str(BANK_PATH))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--dump-prompts", type=str, default="")
    ap.add_argument("--merge", type=str, default="")
    args = ap.parse_args()

    if args.merge:
        parts = [json.loads(Path(p).read_text()) for p in args.merge.split(",") if p.strip()]
        kind = parts[0]["kind"]
        assert all(p["kind"] == kind for p in parts), "cannot merge different kinds"
        rows = [r for p in parts for r in p["episodes"]]
        res = {**{k: v for k, v in parts[0].items() if k not in ("episodes", "summary", "tids")},
               "tids": sorted({r["tid"] for r in rows}), "merged_from": args.merge.split(","),
               "summary": summarize(rows, kind), "episodes": rows}
        out = Path(args.out or OUT_DIR / f"merged_{kind}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
        print(json.dumps(res["summary"], indent=2), flush=True)
        return

    if args.dump_prompts:
        benchmark, _, _ = _libero()
        bd = benchmark.get_benchmark_dict()
        prompts = [NULL_PROMPT]
        for s in SUITES:
            suite = bd[s]()
            prompts += [suite.get_task(i).language for i in range(suite.n_tasks)]
        uniq = list(dict.fromkeys(norm_prompt(p) for p in prompts if norm_prompt(p)))
        Path(args.dump_prompts).write_text("\n".join(uniq) + "\n")
        bank_keys = set(torch.load(args.bank, map_location="cpu", weights_only=True)) if Path(args.bank).exists() else set()
        miss = [p for p in uniq if p not in bank_keys]
        print(f"wrote {len(uniq)} prompts -> {args.dump_prompts}; missing from bank: {len(miss)} {miss}", flush=True)
        return

    torch.set_num_threads(1)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        assert m in MODES, f"unknown mode {m}; choose from {MODES}"

    t0 = time.time()
    if args.swap_test:
        res = run_swap(args, modes, device)
        default_out = OUT_DIR / f"swap_test_libero_goal_s{args.seed}.json"
    elif args.suite:
        res = run_standard(args, modes, device)
        default_out = OUT_DIR / f"{args.suite}_s{args.seed}.json"
    else:
        ap.error("pass --suite SUITE, --swap-test, --dump-prompts FILE or --merge FILES")
    res["summary"] = summarize(res["episodes"], res["kind"])
    res["wall_sec"] = round(time.time() - t0, 1)
    out = Path(args.out) if args.out else default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"=== {res['kind']} eval done in {res['wall_sec']}s -> {out}", flush=True)
    print(json.dumps(res["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
