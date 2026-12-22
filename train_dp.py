"""Train one policy row on the demonstrations.  --z none|oracle|picr  --inject concat|film  --arch dp|bc"""
import argparse, json, time, os
import numpy as np, torch
from torch import nn
from common import *
import dp, picr as P

DEV = "cuda"


def build_dataset(d):
    obs, u, m = d["obs"], d["u"], d["m"]
    N = len(m)
    ts = np.arange(WARMUP, WARMUP + T_POLICY)
    idx_o = ts[:, None] + np.arange(-T_OBS + 1, 1)[None]
    idx_a = np.minimum(ts[:, None] + np.arange(T_PRED)[None], T_TOTAL - 1)   # pad by repeating the last action
    idx_hv = ts[:, None] + np.arange(-HIST, 1)[None]
    idx_hu = ts[:, None] + np.arange(-HIST, 0)[None]
    O = torch.tensor(obs[:, idx_o]).reshape(-1, T_OBS, 4)
    A = torch.tensor(u[:, idx_a]).reshape(-1, T_PRED, 2)
    feats = P.window_features(torch.tensor(obs[:, idx_hv][..., 2:4]).reshape(-1, HIST + 1, 2),
                              torch.tensor(u[:, idx_hu]).reshape(-1, HIST, 2))
    M = torch.tensor(m).repeat_interleave(len(ts))
    return O, A, feats, M


def ema_update(ema, model, decay):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", default="none", choices=["none", "oracle", "picr", "rmareg"])
    ap.add_argument("--inject", default="film", choices=["concat", "film"])
    ap.add_argument("--arch", default="dp", choices=["dp", "bc"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--picr_ckpt", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    name = f"{a.arch}_{a.z}_{a.inject if a.z != 'none' else 'na'}{a.tag}_s{a.seed}"
    d = np.load(f"{DATA}/demos.npz")
    O, A, feats, M = build_dataset(d)
    lo = O.reshape(-1, 4).min(0).values; hi = O.reshape(-1, 4).max(0).values; pad = 0.05 * (hi - lo)
    alo = A.reshape(-1, 2).min(0).values; ahi = A.reshape(-1, 2).max(0).values   # data min/max (Chi et al.): nothing the expert did is clipped
    apad = 0.02 * (ahi - alo); alo, ahi = alo - apad, ahi + apad
    norm = dp.Normalizer((lo - pad).to(DEV), (hi + pad).to(DEV), alo.to(DEV), ahi.to(DEV))
    print(f"action range [N]: {alo.tolist()} .. {ahi.tolist()}", flush=True)
    O, A, feats, M = O.to(DEV), A.to(DEV), feats.to(DEV), M.to(DEV)
    On, An = norm.obs(O), norm.act(A)
    pol = dp.Policy(a.z, a.inject, a.arch).to(DEV)
    Z = None; picr_path = None
    if a.z in ("picr", "rmareg"):
        picr_path = a.picr_ckpt or (f"{RUNS}/picr_s{a.seed}.pt" if a.z == "picr" else f"{RUNS}/rmareg_s{a.seed}.pt")
        if a.z == "picr":
            net, _ = P.load_picr(picr_path, DEV); enc = lambda f: net.encode(f).mu
        else:
            import train_rmareg as R; net = R.load_regressor(picr_path, DEV); enc = lambda f: net(f)[0]
        with torch.no_grad():
            Z = torch.cat([enc(feats[i:i + 8192]) for i in range(0, len(feats), 8192)])
        pol.z_mean.copy_(Z.mean(0)); pol.z_std.copy_(Z.std(0).clamp_min(1e-6))
        del net
    ema = dp.Policy(a.z, a.inject, a.arch).to(DEV); ema.load_state_dict(pol.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    diff = dp.Diffusion(device=DEV)
    opt = torch.optim.AdamW(pol.parameters(), lr=a.lr, weight_decay=1e-6)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / a.steps))))
    nparam = sum(p.numel() for p in pol.parameters())
    N = len(M); print(f"[{name}] params {nparam}  samples {N}  steps {a.steps}", flush=True)
    g = torch.Generator(device=DEV); g.manual_seed(a.seed)
    t0 = time.time(); hist = []
    for step in range(a.steps):
        idx = torch.randint(0, N, (a.bs,), generator=g, device=DEV)
        obs_n, x0 = On[idx], An[idx]
        z = None
        if a.z == "oracle": z = pol.oracle_z(M[idx])
        elif a.z in ("picr", "rmareg"): z = Z[idx]
        if a.arch == "dp":
            t = torch.randint(0, diff.T, (a.bs,), generator=g, device=DEV)
            noise = torch.randn(x0.shape, generator=g, device=DEV)
            xt = diff.add_noise(x0, noise, t)
            loss = nn.functional.mse_loss(pol.eps(xt, t, obs_n, z), noise)
        else:
            loss = nn.functional.mse_loss(pol.bc(obs_n, z), x0)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step(); sched.step()
        ema_update(ema, pol, min(0.999, (1 + step) / (10 + step)))
        if step % 1000 == 0 or step == a.steps - 1:
            el = time.time() - t0
            hist.append(dict(step=step, loss=loss.item(), s=el))
            print(f"  step {step:6d} loss {loss.item():.4f}  {el:6.0f}s  eta {el / max(step, 1) * (a.steps - step) / 60:5.1f} min", flush=True)
    torch.save(dict(ema=ema.state_dict(), model=pol.state_dict(), cfg=dict(z_source=a.z, inject=a.inject, arch=a.arch),
                    norm=norm.state_dict(), picr_ckpt=picr_path, args=vars(a), hist=hist, params=nparam), f"{RUNS}/{name}.pt")
    print(f"saved {RUNS}/{name}.pt  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
