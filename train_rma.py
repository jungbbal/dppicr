"""RMA phase 2: roll out the phase-1 (oracle-z) policy on-policy with action noise, regress mu_psi(m) from the window."""
import argparse, json, time
import numpy as np, torch
from torch import nn
from scipy.stats import spearmanr
from common import *
import picr as P, rma, evaluate as E

DEV = "cuda"


def windows(arr, m):
    obs, u = arr["obs"], arr["u"]
    ts = np.arange(WARMUP, T_TOTAL)
    idx_hv = ts[:, None] + np.arange(-HIST, 1)[None]; idx_hu = ts[:, None] + np.arange(-HIST, 0)[None]
    feats = P.window_features(torch.tensor(obs[:, idx_hv][..., 2:4], dtype=torch.float32).reshape(-1, HIST + 1, 2),
                              torch.tensor(u[:, idx_hu], dtype=torch.float32).reshape(-1, HIST, 2))
    return feats.to(DEV), torch.tensor(m, dtype=torch.float32, device=DEV).repeat_interleave(len(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_ep", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--act_noise", type=float, default=2.0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    pol, norm, ck = E.load_policy(a.policy)
    zp = E.ZProvider("oracle", pol)
    t0 = time.time()
    rng = np.random.default_rng(5000 + a.seed)
    out = E.rollout(pol, norm, zp, rng.uniform(*M_TRAIN, a.n_ep), 5000 + a.seed, act_noise=a.act_noise)
    out_ood = E.rollout(pol, norm, zp, rng.uniform(*M_OOD, 300), 6000 + a.seed, act_noise=a.act_noise)
    print(f"on-policy data: {a.n_ep} eps in {time.time()-t0:.0f}s, success {out['result']['success'].mean():.2f}; ood success {out_ood['result']['success'].mean():.2f}", flush=True)
    F, M = windows(out["arrays"], out["m0"]); Fo, Mo = windows(out_ood["arrays"], out_ood["m0"])
    with torch.no_grad():
        Z, Zo = pol.oracle_z(M), pol.oracle_z(Mo)
    n = len(M); perm = torch.randperm(n, device=DEV); nv = n // 10; vi, ti = perm[:nv], perm[nv:]
    ad = rma.Adapter().to(DEV); ad.set_norm(F[ti])
    opt = torch.optim.Adam(ad.parameters(), 1e-3)
    steps = a.epochs * (len(ti) // 512); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    print(f"[rma_{a.tag}] adapter params {sum(p.numel() for p in ad.parameters())}  windows {n}", flush=True)
    for ep in range(a.epochs):
        ad.train(); tl = []
        for i in range(0, len(ti) - 511, 512):
            idx = ti[torch.randint(0, len(ti), (512,), device=DEV)]
            loss = nn.functional.mse_loss(ad(F[idx]), Z[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl.append(loss.item())
        ad.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(ad(F[vi]), Z[vi]).item()
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"  ep {ep:2d} train {np.mean(tl):.5f} val {vl:.5f}", flush=True)

    def probe(Fx, Mx, Zx):
        with torch.no_grad():
            zh = ad(Fx); md = zp.decode_mass(zh).cpu().numpy(); m = Mx.cpu().numpy()
            A = np.stack([m, np.ones_like(m)], 1); coef, *_ = np.linalg.lstsq(A, md, rcond=None)
            return dict(z_mse=float(nn.functional.mse_loss(zh, Zx).item()), decoded_spearman=float(spearmanr(m, md).correlation),
                        decoded_slope=float(coef[0]), decoded_mae=float(np.abs(md - m).mean()),
                        by_mass={f"{lo:.1f}-{lo+0.5:.1f}": float(md[(m >= lo) & (m < lo + 0.5)].mean()) for lo in np.arange(0.5, 4.0, 0.5) if ((m >= lo) & (m < lo + 0.5)).any()})
    res = dict(val=probe(F[vi], M[vi], Z[vi]), ood=probe(Fo, Mo, Zo), onpolicy_success=float(out["result"]["success"].mean()))
    torch.save(dict(state=ad.state_dict(), cfg=ad.cfg, policy=a.policy, args=vars(a)), f"{RUNS}/rma_{a.tag}.pt")
    json.dump(res, open(f"{RESULTS}/rma_{a.tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
