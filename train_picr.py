"""Pretrain PICR on the excitation set. Loss = 8-step rollout + InfoNCE (episode positives) + KL."""
import argparse, json, time
import numpy as np, torch
from torch import nn
from common import *
import picr as P
from cdelan.training.context_losses import context_infonce_loss, context_kl_loss

DEV = "cuda"
H_ROLL = 8


def make_windows(d):
    """From an episode set -> every window (history HIST transitions, future H_ROLL steps)."""
    obs, u, m = d["obs"], d["u"], d["m"]                  # (N, T+1, 4), (N, T, 2)
    N, T1, _ = obs.shape
    ts = np.arange(HIST, T1 - H_ROLL)                   # window anchor t: history t-12..t, future t..t+7
    idx_h = ts[:, None] + np.arange(-HIST, 1)[None]      # (W, 13) velocity frames
    idx_u = ts[:, None] + np.arange(-HIST, 0)[None]      # (W, 12) input frames
    idx_f = ts[:, None] + np.arange(0, H_ROLL)[None]     # future inputs
    idx_t = ts[:, None] + np.arange(1, H_ROLL + 1)[None] # future targets
    v = obs[..., 2:4]; p = obs[..., 0:2]
    hv = torch.tensor(v[:, idx_h]).reshape(-1, HIST + 1, 2)
    hu = torch.tensor(u[:, idx_u]).reshape(-1, HIST, 2)
    feats = P.window_features(hv, hu)
    start = torch.tensor(np.concatenate([p[:, ts], v[:, ts]], -1)).reshape(-1, 4)
    fu = torch.tensor(u[:, idx_f]).reshape(-1, H_ROLL, 2)
    tgt = torch.tensor(np.concatenate([p[:, idx_t], v[:, idx_t]], -1)).reshape(-1, H_ROLL, 4)
    ep = torch.arange(N).repeat_interleave(len(ts))
    t_in_ep = torch.tensor(ts).repeat(N)
    mm = torch.tensor(m).repeat_interleave(len(ts))
    return dict(feats=feats, start=start, fu=fu, tgt=tgt, ep=ep, t=t_in_ep, m=mm, n_per_ep=len(ts))


def to_dev(w):
    return {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in w.items()}


def second_view(w, idx, rng):
    """For each window, another window of the same episode at least HIST frames away."""
    n = w["n_per_ep"]; ep = (idx // n); t0 = idx % n
    off = torch.randint(HIST, n - HIST, (len(idx),), generator=rng, device=idx.device) if n > 2 * HIST else torch.full_like(idx, HIST)
    t1 = (t0 + off) % n
    return ep * n + t1


def rollout_loss(net, w, idx, z, scale):
    s = w["start"][idx]
    pp, vv = net.rollout(s[:, :2], s[:, 2:], w["fu"][idx], z)
    pred = torch.cat([pp, vv], -1)
    err = (pred - w["tgt"][idx]) / scale
    return err.pow(2).mean(), (pp - w["tgt"][idx][..., :2])[:, -1].norm(dim=-1).mean() * 100  # cm at h=8


def evaluate(net, w, scale, bs=4096):
    net.eval(); errs, mh, mg, mus = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(w["m"]), bs):
            idx = torch.arange(i, min(i + bs, len(w["m"])), device=DEV)
            ctx = net.encode(w["feats"][idx])
            _, cm = rollout_loss(net, w, idx, ctx.z, scale); errs.append(cm.item() * len(idx))
            if net.use_z:
                a, b = net.mhat(ctx.z); mh.append(a.cpu()); mg.append(b.cpu()); mus.append(ctx.mu.cpu())
    out = dict(h8_cm=float(np.sum(errs) / len(w["m"])))
    if net.use_z:
        m = w["m"].cpu().numpy(); mh = torch.cat(mh).numpy(); mg = torch.cat(mg).numpy()
        from scipy.stats import spearmanr
        for name, est in (("mH", mh), ("mg", mg)):
            A = np.stack([m, np.ones_like(m)], 1); coef, *_ = np.linalg.lstsq(A, est, rcond=None)
            r2 = 1 - ((est - A @ coef) ** 2).sum() / ((est - est.mean()) ** 2).sum()
            out[name] = dict(spearman=float(spearmanr(m, est).correlation), slope=float(coef[0]), icpt=float(coef[1]),
                             r2_linear=float(r2), mae=float(np.abs(est - m).mean()),
                             by_mass={f"{lo:.1f}-{lo+0.5:.1f}": float(est[(m >= lo) & (m < lo + 0.5)].mean()) for lo in np.arange(0.5, 4.5, 0.5) if ((m >= lo) & (m < lo + 0.5)).any()})
        out["mu"] = torch.cat(mus).numpy(); out["m_arr"] = m; out["mH_arr"] = mh
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--infonce", type=float, default=0.1)
    ap.add_argument("--kl", type=float, default=1e-4)
    ap.add_argument("--film_limit", type=float, default=1.0)
    ap.add_argument("--film_T", type=float, default=1.0)
    ap.add_argument("--no_z", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = torch.Generator(device=DEV); rng.manual_seed(a.seed)
    d = np.load(f"{DATA}/excite.npz"); d_ood = np.load(f"{DATA}/excite_ood.npz")
    N = len(d["m"]); perm = np.random.default_rng(a.seed).permutation(N); n_val = N // 10
    sub = lambda dd, ids: {k: dd[k][ids] for k in ("obs", "u", "m")}
    wtr = to_dev(make_windows(sub(d, perm[n_val:]))); wva = to_dev(make_windows(sub(d, perm[:n_val])))
    wood = to_dev(make_windows({k: d_ood[k] for k in ("obs", "u", "m")}))
    cfg = dict(use_z=not a.no_z, film_limit=a.film_limit, film_T=a.film_T)
    net = P.PICR(**cfg).to(DEV); net.set_norm(wtr["feats"])
    with torch.no_grad():   # normalize the rollout error by what a constant-velocity model leaves behind
        s = wtr["start"]; h = torch.arange(1, H_ROLL + 1, device=DEV).view(1, -1, 1) * DT
        cv = torch.cat([s[:, None, :2] + h * s[:, None, 2:], s[:, None, 2:].expand(-1, H_ROLL, -1)], -1)
        scale = (cv - wtr["tgt"]).reshape(-1, 4).std(0).view(1, 1, 4).clamp_min(1e-4)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    ntr = len(wtr["m"]); steps = a.epochs * (ntr // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    name = f"picr{'_noz' if a.no_z else ''}{a.tag}_s{a.seed}"
    print(f"[{name}] params {nparam}  train windows {ntr}  val {len(wva['m'])}  ood {len(wood['m'])}  steps {steps}", flush=True)
    hist = []; t0 = time.time(); step = 0
    for ep in range(a.epochs):
        net.train(); acc = []
        for _ in range(ntr // a.bs):
            idx = torch.randint(0, ntr, (a.bs,), generator=rng, device=DEV)
            if net.use_z and a.infonce > 0:
                idx = torch.cat([idx, second_view(wtr, idx, rng)])
            ctx = net.encode(wtr["feats"][idx], sample=True)
            lr_, cm = rollout_loss(net, wtr, idx, ctx.z, scale)
            loss = lr_
            li = torch.zeros((), device=DEV); lk = torch.zeros((), device=DEV); acc1 = 0.0
            if net.use_z:
                li, mi = context_infonce_loss(ctx, wtr["ep"][idx], weight=a.infonce, temperature=0.1, positives="episode")
                lk, _ = context_kl_loss(ctx, a.kl)
                loss = loss + li + lk; acc1 = float(mi.get("infonce_top1_acc", 0.0))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step(); sched.step(); step += 1
            acc.append([lr_.item(), li.item(), lk.item(), cm.item(), acc1])
        va = evaluate(net, wva, scale)
        tr = np.mean(acc, 0)
        row = dict(ep=ep, roll=float(tr[0]), infonce=float(tr[1]), kl=float(tr[2]), train_h8_cm=float(tr[3]), top1=float(tr[4]), val_h8_cm=va["h8_cm"])
        if net.use_z: row["val_mH_spearman"] = va["mH"]["spearman"]; row["val_mH_slope"] = va["mH"]["slope"]
        hist.append(row)
        print(f"  ep {ep:2d} roll {tr[0]:.4f} nce {tr[1]:.3f} top1 {tr[4]:.2f} | val h8 {va['h8_cm']:.3f} cm" +
              (f"  mH rho {va['mH']['spearman']:.3f} slope {va['mH']['slope']:.2f}" if net.use_z else "") + f"  {time.time()-t0:.0f}s", flush=True)
    final = dict(name=name, params=nparam, cfg=cfg, args=vars(a), hist=hist,
                 val={k: v for k, v in evaluate(net, wva, scale).items() if not k.endswith("_arr") and k != "mu"},
                 ood={k: v for k, v in evaluate(net, wood, scale).items() if not k.endswith("_arr") and k != "mu"})
    torch.save(dict(state=net.state_dict(), cfg=cfg, scale=scale.cpu(), args=vars(a), hist=hist), f"{RUNS}/{name}.pt")
    json.dump(final, open(f"{RESULTS}/{name}.json", "w"), indent=1)
    print(json.dumps({k: final[k] for k in ("val", "ood")}, indent=1))


if __name__ == "__main__":
    main()
