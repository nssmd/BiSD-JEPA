"""Level 3 OOD: True Leave-4-Tasks-Out Unseen-Task / Compositional OOD with Frozen SigLIP-Vision + Frozen SigLIP-Text!

Zero hardcode, zero training demos for the 4 held-out tasks (1 per LIBERO suite):
  1. Spatial (held-out position):   "pick up the black bowl from table center and place it on the plate"
  2. Object  (held-out object):     "pick up the bbq sauce and place it in the basket"
  3. Goal    (compositional OOD!):  "put the bowl on top of the cabinet"
                                    (train has "put the wine bottle on top of the cabinet" & "put the bowl on the plate/stove")
  4. LIBERO-10 (held-out long-h):   "pick up the book and place it in the back compartment of the caddy"

Compares two capacity-matched zero-hardcode models sharing the EXACT same frozen SigLIP-Vision (92.9M)
+ frozen SigLIP-Text (110.3M) + proprioception + causal GRU + token-level PhaseAttn:
  - lang_bc_vt : Direct action BC (no BiSD split, no tangent loss)
  - bisd_v7_vt : BiSD shared/private split + calibrated per-block SIGReg + cross-modal supply hinges
                 + bilinear tangent alignment + odd-symmetric actor_xyz
"""
from __future__ import annotations
import argparse, collections, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/mnt/data/zimo/bisd_jepa_exp/code")
from bisd import metrics as M
from bisd import readouts as R
from bisd.losses import decorrelation
from bisd.models import Projector
from bisd.sigreg import SIGReg
from run_libero_v6_siglip import BANK_PATH, CalibLayer, DATA_CACHE, HIST_LEN, HIST_STRIDE, NULL_PROMPT, TAU, bank_lang_table, norm_prompt

SIGLIP_VIS_TS = Path("/mnt/data/zimo/bisd_jepa_exp/runs/libero_ckpts_v6/siglip_vision_ts.pt")
FEAT_CACHE = Path("/mnt/data/zimo/bisd_jepa_exp/data/processed/libero_240_siglip_vis768.pt")
CKPT_DIR = Path("/mnt/data/zimo/bisd_jepa_exp/runs/libero_ckpts_v7_ood")
OUT_DIR = Path("/mnt/data/zimo/bisd_jepa_exp/runs/real_results/libero_v7_ood")

HELDOUT_TASKS = [
    ("libero_spatial", "pick up the black bowl from table center and place it on the plate"),
    ("libero_object",  "pick up the bbq sauce and place it in the basket"),
    ("libero_goal",    "put the bowl on top of the cabinet"),
    ("libero_10",      "pick up the book and place it in the back compartment of the caddy"),
]
HELDOUT_SET = {norm_prompt(p) for _, p in HELDOUT_TASKS}


def preprocess_siglip_224(uint8_bchw: torch.Tensor) -> torch.Tensor:
    x = uint8_bchw.float() / 255.0
    if x.shape[-2:] != (224, 224):
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    return (x - 0.5) / 0.5


def build_or_load_vis_features(device):
    if FEAT_CACHE.exists():
        return torch.load(FEAT_CACHE, map_location="cpu", weights_only=False)
    raw = torch.load(DATA_CACHE, map_location="cpu", weights_only=False)
    ts = torch.jit.load(str(SIGLIP_VIS_TS), map_location=device).eval()
    v_list, w_list = [], []
    t0 = time.time()
    with torch.no_grad():
        for ep in raw["ep_data"]:
            iv = preprocess_siglip_224(ep["img"].to(device))
            iw = preprocess_siglip_224(ep["wimg"].to(device))
            fv, fw = [], []
            for i in range(0, len(iv), 64):
                fv.append(ts(iv[i:i+64]).half().cpu())
                fw.append(ts(iw[i:i+64]).half().cpu())
            v_list.append(torch.cat(fv, 0))
            w_list.append(torch.cat(fw, 0))
    out = {"v_feats": v_list, "w_feats": w_list}
    torch.save(out, FEAT_CACHE)
    print(f"[vis-cache] extracted SigLIP-Vision 768-D for {len(v_list)} eps in {time.time()-t0:.1f}s -> {FEAT_CACHE}", flush=True)
    return out


class BiSDV7SigLIPVT(nn.Module):
    def __init__(self, mode: str, dim: int = 256, zdim: int = 192, d_sig: int = 768, k_rank: int = 16):
        super().__init__()
        self.mode, self.dim, self.zdim, self.k = mode, dim, zdim, k_rank
        self.use_split = (mode == "bisd_v7_vt")
        self.has_tangent = (mode == "bisd_v7_vt")
        d = dim // 2
        self.d_sh = d
        # Trainable adapters on frozen SigLIP-Vision (agentview + wrist) & frozen SigLIP-Text + proprio
        self.v_adp = nn.Sequential(nn.LayerNorm(d_sig), nn.Linear(d_sig, dim), nn.GELU(), nn.Linear(dim, dim))
        self.w_adp = nn.Sequential(nn.LayerNorm(d_sig), nn.Linear(d_sig, dim), nn.GELU(), nn.Linear(dim, dim))
        self.p_enc = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.l_pool = nn.Sequential(nn.LayerNorm(d_sig), nn.Linear(d_sig, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.l_seq = nn.Sequential(nn.LayerNorm(d_sig), nn.Linear(d_sig, dim))

        if self.use_split:
            for k in ("v", "w", "p", "l"):
                setattr(self, f"proj_{k}_sh", Projector(d, dim * 2, zdim // 2))
                setattr(self, f"proj_{k}_pr", Projector(dim - d, dim * 2, zdim // 2))
                setattr(self, f"cal_{k}_sh", CalibLayer(zdim // 2))
                setattr(self, f"cal_{k}_pr", CalibLayer(zdim // 2))
        else:
            for k in ("v", "w", "p", "l"):
                setattr(self, f"proj_{k}", Projector(dim, dim * 2, zdim))
                setattr(self, f"cal_{k}", CalibLayer(zdim))

        self.Ds, self.Df, self.Dl = (zdim // 2) * 3, zdim * 3, zdim // 2
        self.fwd_dyn = nn.Sequential(nn.Linear(self.Df + 70, 384), nn.GELU(), nn.Linear(384, 384), nn.GELU(), nn.Linear(384, self.Df))
        self.hist_v_proj = nn.Linear(dim, 32)
        self.hist_gru = nn.GRU(32 + 8, 96, batch_first=True)
        self.prog_head = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1))
        self.phase_q = nn.Linear(96, dim)
        self.phase_k = nn.Linear(dim, dim)
        self.phase_v = nn.Linear(dim, dim)
        self.phase_gate = nn.Parameter(torch.tensor(0.1))

        self.J_net = nn.Sequential(nn.Linear(self.Ds, 256), nn.GELU(), nn.Linear(256, self.Ds * k_rank))
        self.g_net = nn.Sequential(nn.Linear(self.Dl, 128), nn.GELU(), nn.Linear(128, k_rank))
        self.drift_net = nn.Sequential(nn.Linear(self.Ds + self.Dl, 256), nn.GELU(), nn.Linear(256, self.Ds))
        self.actor_xyz = nn.Sequential(nn.Linear(self.Df + self.Ds, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 30))
        self.actor_wg = nn.Sequential(nn.Linear(self.Df + self.Ds + 1, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 40))

    def _proj(self, k: str, h: torch.Tensor):
        if self.use_split:
            d = self.d_sh
            zsh = getattr(self, f"cal_{k}_sh")(getattr(self, f"proj_{k}_sh")(h[..., :d]))
            zpr = getattr(self, f"cal_{k}_pr")(getattr(self, f"proj_{k}_pr")(h[..., d:]))
            return zsh, zpr
        z = getattr(self, f"cal_{k}")(getattr(self, f"proj_{k}")(h))
        return z[..., : self.zdim // 2], z[..., self.zdim // 2 :]

    def encode_history(self, vh_seq, st_seq, aug=False):
        B, K, D = vh_seq.shape
        v_emb = self.v_adp(vh_seq.reshape(B * K, D)).view(B, K, -1)
        v32 = self.hist_v_proj(v_emb.detach())
        st_in = (st_seq + 0.03 * torch.randn_like(st_seq)) if aug else st_seq
        out, _ = self.hist_gru(torch.cat([v32, st_in], -1))
        h = out[:, -1]
        return h, torch.sigmoid(self.prog_head(h))

    def encode_lang(self, lang_tab, h_hist):
        seq, pool, valid = lang_tab
        hl = self.l_pool(pool)
        s = self.l_seq(seq)
        q = self.phase_q(h_hist)
        sc = torch.einsum("bd,nld->bnl", q, self.phase_k(s)) / math.sqrt(self.dim)
        a = sc.masked_fill(~valid[None], -1e4).softmax(-1)
        hl_all = hl[None] + torch.tanh(self.phase_gate) * torch.einsum("bnl,nld->bnd", a, self.phase_v(s))
        B, N, D = hl_all.shape
        zsh, zpr = self._proj("l", hl_all.reshape(B * N, D))
        return hl_all, zsh.view(B, N, -1), zpr.view(B, N, -1)

    def encode_state(self, fv, fw, st):
        hv, hw, hp = self.v_adp(fv), self.w_adp(fw), self.p_enc(st)
        zv_sh, zv_pr = self._proj("v", hv)
        zw_sh, zw_pr = self._proj("w", hw)
        zp_sh, zp_pr = self._proj("p", hp)
        z_sh = torch.cat([zv_sh, zw_sh, zp_sh], -1)
        z_full = torch.cat([z_sh, zv_pr, zw_pr, zp_pr], -1)
        return {"hv": hv, "hw": hw, "hp": hp, "zv_sh": zv_sh, "zw_sh": zw_sh, "zp_sh": zp_sh,
                "zv_pr": zv_pr, "zw_pr": zw_pr, "zp_pr": zp_pr, "z_sh": z_sh, "z_full": z_full}

    def predict_intent(self, z_sh, z_l):
        zs = z_sh.detach()
        if z_l.dim() == 3:
            B, N, _ = z_l.shape
            J = self.J_net(zs).view(B, self.Ds, self.k)
            g = self.g_net(z_l.reshape(B * N, -1)).view(B, N, self.k)
            dz = torch.einsum("bdk,bnk->bnd", J, g)
            zs_e = zs.unsqueeze(1).expand(-1, N, -1)
            return dz + self.drift_net(torch.cat([zs_e, z_l], -1))
        J = self.J_net(zs).view(-1, self.Ds, self.k)
        dz = torch.bmm(J, self.g_net(z_l).unsqueeze(-1)).squeeze(-1)
        return dz + self.drift_net(torch.cat([zs, z_l], -1))

    def predict_actions(self, z_full, dz, prog):
        x = lambda d: self.actor_xyz(torch.cat([z_full, d], -1))
        xyz = (0.5 * (x(dz) - x(-dz))).view(-1, 10, 3)
        wg = self.actor_wg(torch.cat([z_full, dz, prog], -1)).view(-1, 10, 4)
        return torch.cat([xyz, wg], -1)

    @torch.no_grad()
    def policy_step(self, fv, fw, st_norm, vh_seq, st_seq, lang_tab):
        h_hist, prog = self.encode_history(vh_seq, st_seq, aug=False)
        o = self.encode_state(fv, fw, st_norm)
        _, zl_all, _ = self.encode_lang(lang_tab, h_hist)
        dz = self.predict_intent(o["z_sh"], zl_all[:, 0])
        return self.predict_actions(o["z_full"], dz, prog)


def train_ood_v7(mode: str, steps: int = 3000, bs: int = 64, seed: int = 0):
    device = torch.device("cuda")
    torch.manual_seed(seed); np.random.seed(seed)
    raw = torch.load(DATA_CACHE, map_location="cpu", weights_only=False)
    vis = build_or_load_vis_features(device)
    bank = torch.load(BANK_PATH, map_location="cpu", weights_only=True)

    # STRICT LEAVE-4-TASKS-OUT SPLIT: 0 training frames from the 4 held-out tasks!
    train_prompts = sorted(list({norm_prompt(e["prompt"]) for e in raw["ep_data"] if norm_prompt(e["prompt"]) not in HELDOUT_SET}))
    assert len(train_prompts) == 36, f"expected 36 train tasks, got {len(train_prompts)}"
    p2id = {p: i for i, p in enumerate(train_prompts)}

    ep_vf, ep_wf, ep_st, ep_act, ep_tid = [], [], [], [], []
    train_pairs, ood_pairs = [], []
    tr_ep_ids = []
    for ei, ep in enumerate(raw["ep_data"]):
        p = norm_prompt(ep["prompt"])
        ep_vf.append(vis["v_feats"][ei].float())
        ep_wf.append(vis["w_feats"][ei].float())
        ep_st.append(ep["state"].float())
        ep_act.append(ep["actions"].float())
        ep_tid.append(p2id.get(p, -1))

    # Build train pairs STRICTLY from train split of the 36 seen tasks!
    for ei, t in raw["splits"]["train"]:
        p = norm_prompt(raw["ep_data"][ei]["prompt"])
        if p not in HELDOUT_SET:
            train_pairs.append((ei, t))
            tr_ep_ids.append(ei)
    for ei, t in raw["splits"]["test"]:
        p = norm_prompt(raw["ep_data"][ei]["prompt"])
        if p in HELDOUT_SET:
            ood_pairs.append((ei, t))

    tr_ep_ids = sorted(set(tr_ep_ids))
    st_all = torch.cat([ep_st[i] for i in tr_ep_ids], 0)
    mu, sd = st_all.mean(0), st_all.std(0).clamp(min=1e-4)

    # Move compact 768-D features to GPU for blazing speed!
    offsets, vf_c, wf_c, st_c, act_c, tid_c, prg_c = [], [], [], [], [], [], []
    cur = 0
    for ei in range(len(ep_vf)):
        T = len(ep_vf[ei])
        offsets.append(cur); cur += T
        vf_c.append(ep_vf[ei]); wf_c.append(ep_wf[ei])
        st_c.append((ep_st[ei] - mu) / sd)
        act_c.append(ep_act[ei])
        tid_c.append(torch.full((T,), ep_tid[ei], dtype=torch.long))
        prg_c.append(torch.linspace(0.0, 1.0, T))
    g_vf = torch.cat(vf_c, 0).to(device)
    g_wf = torch.cat(wf_c, 0).to(device)
    g_st = torch.cat(st_c, 0).to(device)
    g_act = torch.cat(act_c, 0).to(device)
    g_tid = torch.cat(tid_c, 0).to(device)
    g_prg = torch.cat(prg_c, 0).to(device)

    lang_tab = bank_lang_table(bank, train_prompts + [NULL_PROMPT], device)
    null_idx = len(train_prompts)

    model = BiSDV7SigLIPVT(mode).to(device)
    sigreg = SIGReg(num_slices=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.02)
    rng = np.random.default_rng(seed)
    n_tr = len(train_pairs)

    def demand(z):
        zf = z.float()
        return R.demand(zf, sigreg(zf), sigreg.zero_value(*zf.shape, zf.device), 1.0)

    t0 = time.time()
    for step in range(steps):
        lr = 4e-4 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for pg in opt.param_groups: pg["lr"] = lr
        sel = rng.integers(0, n_tr, size=bs)
        i_t, i_f, h_idx = [], [], []
        for s_i in sel:
            ei, t = train_pairs[int(s_i)]
            o = offsets[ei]
            i_t.append(o + t); i_f.append(o + t + TAU)
            h_idx.append([o + max(0, t - (HIST_LEN - 1 - k) * HIST_STRIDE) for k in range(HIST_LEN)])
        it = torch.tensor(i_t, device=device)
        ifut = torch.tensor(i_f, device=device)
        hi = torch.tensor(h_idx, device=device)

        fv_t, fw_t, st_t, act_gt, tid, prg_gt = g_vf[it], g_wf[it], g_st[it], g_act[it], g_tid[it], g_prg[it]
        fv_f, fw_f, st_f = g_vf[ifut], g_wf[ifut], g_st[ifut]
        vh, sh = g_vf[hi], g_st[hi]

        opt.zero_grad(set_to_none=True)
        h_hist, prog_p = model.encode_history(vh, sh, aug=True)
        ot = model.encode_state(fv_t, fw_t, st_t)
        with torch.no_grad():
            of = model.encode_state(fv_f, fw_f, st_f)
        hl_all, zl_all, _ = model.encode_lang(lang_tab, h_hist)

        drop = torch.rand(bs, device=device) < 0.1
        rows = torch.where(drop, torch.full_like(tid, null_idx), tid)
        ar = torch.arange(bs, device=device)
        zl = zl_all[ar, rows]
        zl_cands = zl_all[:, :null_idx]
        real = ~drop

        loss = 0.5 * F.mse_loss(prog_p.squeeze(-1), prg_gt)
        if model.use_split:
            # World model + BiSD spectral decoupling (per-block SIGReg + decorrelation + cross-modal hinges)
            pred_f = model.fwd_dyn(torch.cat([ot["z_full"], act_gt.reshape(bs, 70)], -1))
            loss = loss + 0.5 * F.mse_loss(pred_f, of["z_full"].detach())
            d = model.d_sh
            def k_read(h, z): return R.supply(h.float(), z.float(), 1.0, 0.1)
            for k in ("v", "w", "p"):
                hk = ot[f"h{k}"]
                zsh_k, zpr_k = ot[f"z{k}_sh"], ot[f"z{k}_pr"]
                loss = loss + 0.15 * decorrelation(hk[:, :d], hk[:, d:])
                d_sh, d_pr = demand(zsh_k), demand(zpr_k)
                loss = loss + 0.10 * (sigreg(zsh_k) + sigreg(zpr_k))
                loss = loss + 0.05 * (R.supply_hinge(d_sh, k_read(hk[:, :d], zsh_k)) + R.supply_hinge(d_pr, k_read(hk[:, d:], zpr_k)))
            # Cross-modal supply hinges between V/W/P shared blocks
            d_v, d_w, d_p = demand(ot["zv_sh"]), demand(ot["zw_sh"]), demand(ot["zp_sh"])
            k_v = k_read(ot["hv"][:, :d], ot["zv_sh"])
            k_w = k_read(ot["hw"][:, :d], ot["zw_sh"])
            k_p = k_read(ot["hp"][:, :d], ot["zp_sh"])
            loss = loss + 0.05 * (R.supply_hinge(d_v, k_w) + R.supply_hinge(d_w, k_v) + R.supply_hinge(d_v, k_p) + R.supply_hinge(d_p, k_v))

            true_dz = of["z_sh"] - ot["z_sh"]
            tgt_dz = true_dz.detach()
            pred_dz = model.predict_intent(ot["z_sh"], zl)
            cos_l = 1.0 - F.cosine_similarity(pred_dz, tgt_dz, dim=1).mean()
            loss = loss + 1.2 * cos_l + 0.4 * (pred_dz - tgt_dz).pow(2).mean()
            cand = model.predict_intent(ot["z_sh"], zl_cands)
            if bool(real.any()):
                loss = loss + 0.08 * F.cross_entropy(F.cosine_similarity(cand[real], tgt_dz[real].unsqueeze(1), dim=-1) / 0.2, tid[real])
            pp = prog_p.detach()
            pa = model.predict_actions(ot["z_full"], pred_dz, pp)
            loss = loss + 5.0 * (F.mse_loss(pa, act_gt) + 0.35 * F.l1_loss(pa, act_gt))
        else:
            # Capacity-matched lang_bc_vt: direct action BC only
            pp = prog_p.detach()
            pa = model.predict_actions(ot["z_full"], model.predict_intent(ot["z_sh"], zl), pp)
            loss = loss + 5.0 * (F.mse_loss(pa, act_gt) + 0.35 * F.l1_loss(pa, act_gt))

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"  [{mode}] step {step:4d} loss={float(loss):.4f} ({time.time()-t0:.0f}s)", flush=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ck_path = CKPT_DIR / f"{mode}_s{seed}.pt"
    torch.save({
        "mode": mode, "seed": seed, "state_dict": model.state_dict(),
        "state_mu": mu, "state_sd": sd, "train_prompts": train_prompts,
        "heldout_tasks": HELDOUT_TASKS,
        "params_trainable": sum(p.numel() for p in model.parameters()),
    }, ck_path)
    print(f"Saved {ck_path} (trainable={sum(p.numel() for p in model.parameters())/1e6:.2f}M, time={time.time()-t0:.1f}s)", flush=True)


def eval_ood_mujoco(modes, eps=5, seed=0, out_json=None):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from eval_libero_v6_mujoco import LangBank, quat2axisangle

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = LangBank(BANK_PATH, device)
    vis_ts = torch.jit.load(str(SIGLIP_VIS_TS), map_location=device).eval()

    policies = {}
    for m in modes:
        ck = torch.load(CKPT_DIR / f"{m}_s{seed}.pt", map_location="cpu", weights_only=False)
        mod = BiSDV7SigLIPVT(m).to(device).eval()
        mod.load_state_dict(ck["state_dict"])
        policies[m] = (mod, ck["state_mu"].float(), ck["state_sd"].float())

    bdict = benchmark.get_benchmark_dict()
    res = {"heldout_unseen_tasks": [], "summary": {}}
    for sname, target_lang in HELDOUT_TASKS:
        suite = bdict[sname]()
        tid = next(i for i in range(suite.n_tasks) if norm_prompt(suite.get_task(i).language) == norm_prompt(target_lang))
        task = suite.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = suite.get_task_init_states(tid)
        ltab = bank.table(task.language)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
        env.seed(0)
        ms = 400 if sname == "libero_10" else 280
        for m in modes:
            mod, mu, sd = policies[m]
            ok = 0
            for ep in range(eps):
                env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                vh_list, st_list = [], []
                plan = collections.deque()
                succ, t = False, 0
                while t < ms:
                    if not plan:
                        im = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wm = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        both = torch.from_numpy(np.stack([im, wm], 0)).permute(0, 3, 1, 2).float().to(device)
                        both96 = F.interpolate(both, size=(96, 96), mode="bilinear", align_corners=False).clamp(0, 255).to(torch.uint8)
                        with torch.no_grad():
                            feats = vis_ts(preprocess_siglip_224(both96))
                        fv, fw = feats[0:1], feats[1:2]
                        st_raw = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
                        st_n = ((torch.from_numpy(st_raw) - mu) / sd).unsqueeze(0).to(device)
                        vh_list.append(fv[0]); st_list.append(st_n[0])
                        L = len(vh_list)
                        idxs = [max(0, L - 1 - (HIST_LEN - 1 - k) * HIST_STRIDE) for k in range(HIST_LEN)]
                        vh_seq = torch.stack([vh_list[i] for i in idxs], 0).unsqueeze(0)
                        st_seq = torch.stack([st_list[i] for i in idxs], 0).unsqueeze(0)
                        chunk = mod.policy_step(fv, fw, st_n, vh_seq, st_seq, ltab)[0].cpu().numpy()
                        for k in range(5):
                            a = np.array(chunk[k], dtype=np.float64)
                            a[:6] = np.clip(a[:6], -1.0, 1.0)
                            a[6] = 1.0 if a[6] > 0.0 else -1.0
                            plan.append(a)
                    obs, _, done, _ = env.step(plan.popleft().tolist())
                    t += 1
                    if done or env.check_success():
                        succ = True; break
                ok += int(succ)
                res["heldout_unseen_tasks"].append({"suite": sname, "task": task.language, "mode": m, "ep": ep, "success": int(succ), "steps": t})
            print(f"[L3 UNSEEN OOD] {sname:14s} | {m:12s}: {ok}/{eps} ({100*ok/eps:5.1f}%) | {task.language[:55]}", flush=True)
        env.close()

    for m in modes:
        em = [e for e in res["heldout_unseen_tasks"] if e["mode"] == m]
        ok = sum(e["success"] for e in em)
        res["summary"][m] = {"ok": ok, "n": len(em), "sr": round(100.0 * ok / max(len(em), 1), 1)}
    print("=== L3 UNSEEN-TASK OOD SUMMARY ===", json.dumps(res["summary"], indent=2), flush=True)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "eval"])
    ap.add_argument("--mode", default="bisd_v7_vt")
    ap.add_argument("--modes", default="lang_bc_vt,bisd_v7_vt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_DIR / "l3_unseen_ood.json"))
    args = ap.parse_args()
    if args.stage == "train":
        train_ood_v7(args.mode, steps=args.steps, seed=args.seed)
    else:
        eval_ood_mujoco([m.strip() for m in args.modes.split(",")], eps=args.eps, seed=args.seed, out_json=args.out)


if __name__ == "__main__":
    main()
