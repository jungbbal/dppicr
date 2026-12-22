"""Closed-loop evaluation: batched episodes, a DDIM plan every T_ACT steps, the context z at every step.

z sources at test time: none | oracle (true current m through the policy's own mu_psi) | picr (frozen encoder)
| rma (adapter regressing mu_psi(m) from the window).  --stale freezes z at the jump (diagnostic).
"""
import argparse, json, os
import numpy as np, torch
from common import *
import sim, dp, picr as P

DEV = "cuda"
M_GRID = np.linspace(0.05, 6.0, 1191)


def load_policy(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    pol = dp.Policy(**ck["cfg"]).to(DEV); pol.load_state_dict(ck["ema"]); pol.eval()
    nm = ck["norm"]
    norm = dp.Normalizer(nm["lo"].to(DEV), nm["hi"].to(DEV), nm.get("alo", None), nm.get("ahi", None))
    if nm.get("alo") is not None: norm.alo, norm.ahi = nm["alo"].to(DEV), nm["ahi"].to(DEV)
    return pol, norm, ck


class ZProvider:
    def __init__(self, kind, pol, picr_net=None, adapter=None):
        self.kind, self.pol, self.picr, self.adapter = kind, pol, picr_net, adapter
        self.grid_z = None
        if (kind in ("oracle", "rma", "rma_proj") or kind.startswith("oracle_noise")) and pol.mu is not None:
            with torch.no_grad():
                self.grid_z = pol.oracle_z(torch.tensor(M_GRID, dtype=torch.float32, device=DEV))

    def decode_mass(self, z):
        """Nearest mu_psi(m) on a grid: the mass a z 'means' to the policy (oracle / rma rows)."""
        d = torch.cdist(z, self.grid_z)
        return torch.tensor(M_GRID, dtype=torch.float32, device=DEV)[d.argmin(1)]

    @torch.no_grad()
    def __call__(self, feats, m):
        if self.kind == "none":
            return None, None
        if self.kind == "oracle":
            z = self.pol.oracle_z(m); return z, m.clone()
        if self.kind.startswith("oracle_noise"):   # sensitivity probe: true mu(m) + N(0, sigma^2) per step
            sig = float(self.kind.split(":")[1]); z = self.pol.oracle_z(m); return z + sig * torch.randn_like(z), m.clone()
        if self.kind == "picr":
            ctx = self.picr.encode(feats); mh, _ = self.picr.mhat(ctx.mu); return ctx.mu, mh
        if self.kind == "rmareg":
            z, mh = self.picr(feats); return z, mh
        if self.kind == "rma":
            z = self.adapter(feats); return z, self.decode_mass(z)
        if self.kind == "rma_proj":   # diagnostic: snap the adapter's z back onto the mu_psi curve the policy was trained on
            md = self.decode_mass(self.adapter(feats)); return self.pol.oracle_z(md), md
        raise ValueError(self.kind)


def window_feats(env):
    obs = np.stack(env.log_obs[-(HIST + 1):], 1)
    u = np.stack(env.log_u[-HIST:], 1)
    return P.window_features(torch.tensor(obs[..., 2:4], dtype=torch.float32, device=DEV),
                             torch.tensor(u, dtype=torch.float32, device=DEV))


def rollout(pol, norm, zprov, m, seed, jump_to=None, stale=False, act_noise=0.0, ddim_steps=dp.N_DDIM):
    n = len(m); env = sim.Batch(m, seed); env.warmup()
    diff = dp.Diffusion(device=DEV); g = torch.Generator(device=DEV); g.manual_seed(seed)
    rng = np.random.default_rng(seed + 999)
    zs, mhs, plan, z_frozen = [], [], None, None
    for step in range(T_POLICY):
        t = WARMUP + step
        if jump_to is not None and t == JUMP_STEP:
            env.m[:] = jump_to
        feats = window_feats(env); mt = torch.tensor(env.m, dtype=torch.float32, device=DEV)
        with torch.no_grad():
            z, mh = zprov(feats, mt)
            if stale and jump_to is not None and t >= JUMP_STEP and z is not None:
                if z_frozen is None:
                    z_frozen = z.clone()
                z = z_frozen
            if step % T_ACT == 0:
                obs = torch.tensor(np.stack(env.log_obs[-T_OBS:], 1), dtype=torch.float32, device=DEV)
                on = norm.obs(obs)
                if pol.arch == "dp":
                    x = diff.ddim_sample(lambda xx, tt: pol.eps(xx, tt, on, z), (n, T_PRED, 2), ddim_steps, DEV, g)
                else:
                    x = pol.bc(on, z)
                plan = norm.unact(x).cpu().numpy()
        u = plan[:, step % T_ACT]
        if act_noise > 0:
            u = u + rng.normal(0, act_noise, u.shape)
        env.step(u)
        zs.append(None if z is None else z.cpu().numpy()); mhs.append(None if mh is None else mh.cpu().numpy())
    return dict(result=env.result(), side=env.side(), arrays=env.arrays(), m0=np.asarray(m, np.float32),
                z=None if zs[0] is None else np.stack(zs, 1), mhat=None if mhs[0] is None else np.stack(mhs, 1))


def masses(cond, n, seed):
    rng = np.random.default_rng(seed)
    if cond == "id": return rng.uniform(*M_TRAIN, n)
    if cond == "ood": return rng.uniform(*M_OOD, n)
    if cond.startswith("jump"): return np.full(n, JUMP_FROM)
    raise ValueError(cond)


def adaptation_time(mhat, target, tol=0.3, hold=5):
    """Steps after the jump until |mhat - target| < tol for `hold` consecutive steps; NaN if never."""
    if mhat is None: return None
    seg = mhat[:, JUMP_STEP - WARMUP:]
    ok = np.abs(seg - target) < tol
    out = np.full(len(seg), np.nan)
    for i in range(len(seg)):
        c = 0
        for k in range(len(ok[i])):
            c = c + 1 if ok[i, k] else 0
            if c >= hold:
                out[i] = k - hold + 1; break
    return out


def summarize(out, cond):
    r = out["result"]; m0 = out["m0"]
    d = dict(n=len(m0), success=float(r["success"].mean()), success_loose=float(r["success_loose"].mean()),
             final_err_mean=float(r["final_err"].mean()), final_err_median=float(np.median(r["final_err"])),
             final_speed_mean=float(r["final_speed"].mean()), collided=float(r["collided"].mean()),
             side_left=float((out["side"] == -1).mean()), side_right=float((out["side"] == 1).mean()))
    if cond == "ood":
        d["by_bin"] = {}
        for lo in np.arange(M_OOD[0], M_OOD[1], 0.5):
            s = (m0 >= lo) & (m0 < lo + 0.5)
            if s.any():
                d["by_bin"][f"{lo:.1f}-{lo+0.5:.1f}"] = dict(success=float(r["success"][s].mean()), final_err=float(r["final_err"][s].mean()), collided=float(r["collided"][s].mean()))
    if cond.startswith("jump") and out["mhat"] is not None:
        ta = adaptation_time(out["mhat"], JUMP_TO)
        d["t_adapt_steps_median"] = float(np.nanmedian(ta)) if np.isfinite(ta).any() else None
        d["t_adapt_never_frac"] = float(np.isnan(ta).mean())
        d["mhat_after_jump_mean"] = float(out["mhat"][:, -20:].mean()); d["mhat_before_jump_mean"] = float(out["mhat"][:, :JUMP_STEP - WARMUP].mean())
    if out["mhat"] is not None and not cond.startswith("jump"):
        mh = out["mhat"][:, 20:].mean(1)     # settled estimate per episode
        from scipy.stats import spearmanr
        A = np.stack([m0, np.ones_like(m0)], 1); coef, *_ = np.linalg.lstsq(A, mh, rcond=None)
        d["mhat"] = dict(spearman=float(spearmanr(m0, mh).correlation), slope=float(coef[0]), icpt=float(coef[1]), mae=float(np.abs(mh - m0).mean()))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--zsrc", default=None, help="none|oracle|picr|rma (default: the policy's own source)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--picr_ckpt", default=None)
    ap.add_argument("--conds", nargs="+", default=["id", "ood", "jump"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--stale", action="store_true")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    pol, norm, ck = load_policy(a.policy)
    kind = a.zsrc or ck["cfg"]["z_source"]
    picr_net = adapter = None
    if kind == "picr":
        picr_net, _ = P.load_picr(a.picr_ckpt or ck["picr_ckpt"], DEV)
    if kind == "rmareg":
        import train_rmareg as R; picr_net = R.load_regressor(a.picr_ckpt or ck["picr_ckpt"], DEV)
    if kind in ("rma", "rma_proj"):
        import rma
        adapter = rma.load_adapter(a.adapter, DEV)
    zprov = ZProvider(kind, pol, picr_net, adapter)
    summ = {}
    for cond in a.conds:
        m = masses(cond, a.n, a.seed)
        out = rollout(pol, norm, zprov, m, a.seed, jump_to=JUMP_TO if cond.startswith("jump") else None, stale=a.stale)
        summ[cond] = summarize(out, cond)
        np.savez_compressed(f"{RESULTS}/traj_{a.tag}_{cond}.npz", p=out["arrays"]["p"].astype(np.float32), m0=out["m0"],
                            z=out["z"] if out["z"] is not None else np.zeros(0), mhat=out["mhat"] if out["mhat"] is not None else np.zeros(0),
                            success=out["result"]["success"], final_err=out["result"]["final_err"], collided=out["result"]["collided"], side=out["side"])
        print(a.tag, cond, json.dumps({k: v for k, v in summ[cond].items() if k != "by_bin"}), flush=True)
    summ["_meta"] = dict(policy=a.policy, zsrc=kind, adapter=a.adapter, stale=a.stale, n=a.n, seed=a.seed, params=ck.get("params"))
    json.dump(summ, open(f"{RESULTS}/eval_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
