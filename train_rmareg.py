"""RMA-z as a FROZEN regressor (the apples-to-apples counterpart of the frozen PICR encoder).

Same Conv1d adaptation module, same excitation windows as PICR, trained to regress the privileged mass through a
4-d bottleneck z (the layer the policy later reads). No dynamics structure anywhere."""
import argparse, json
import numpy as np, torch
from torch import nn
from scipy.stats import spearmanr
from common import *
import rma, train_picr as TP

DEV = "cuda"


class Regressor(nn.Module):
    def __init__(self, zdim=LATENT, width=150):
        super().__init__()
        self.enc = rma.Adapter(zdim, width)
        self.head = nn.Linear(zdim, 1)

    def forward(self, feats):
        z = self.enc(feats); return z, self.head(z).squeeze(-1)


def load_regressor(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = Regressor(**ck["cfg"]).to(device); net.load_state_dict(ck["state"]); net.eval(); return net


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args(); torch.manual_seed(a.seed)
    d = np.load(f"{DATA}/excite.npz"); d_ood = np.load(f"{DATA}/excite_ood.npz")
    N = len(d["m"]); perm = np.random.default_rng(a.seed).permutation(N); n_val = N // 10
    sub = lambda dd, ids: {k: dd[k][ids] for k in ("obs", "u", "m")}
    wtr = TP.to_dev(TP.make_windows(sub(d, perm[n_val:]))); wva = TP.to_dev(TP.make_windows(sub(d, perm[:n_val])))
    wood = TP.to_dev(TP.make_windows({k: d_ood[k] for k in ("obs", "u", "m")}))
    net = Regressor().to(DEV); net.enc.set_norm(wtr["feats"])
    opt = torch.optim.Adam(net.parameters(), 1e-3); n = len(wtr["m"]); steps = a.epochs * (n // 512)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(a.epochs):
        net.train()
        for _ in range(n // 512):
            idx = torch.randint(0, n, (512,), device=DEV)
            _, mh = net(wtr["feats"][idx]); loss = nn.functional.mse_loss(mh, wtr["m"][idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    def probe(w):
        net.eval()
        with torch.no_grad():
            mh = torch.cat([net(w["feats"][i:i + 8192])[1] for i in range(0, len(w["m"]), 8192)]).cpu().numpy(); m = w["m"].cpu().numpy()
        A = np.stack([m, np.ones_like(m)], 1); coef, *_ = np.linalg.lstsq(A, mh, rcond=None)
        return dict(spearman=float(spearmanr(m, mh).correlation), slope=float(coef[0]), mae=float(np.abs(mh - m).mean()),
                    by_mass={f"{lo:.1f}-{lo+0.5:.1f}": float(mh[(m >= lo) & (m < lo + 0.5)].mean()) for lo in np.arange(0.5, 4.5, 0.5) if ((m >= lo) & (m < lo + 0.5)).any()})
    res = dict(val=probe(wva), ood=probe(wood), params=sum(p.numel() for p in net.parameters()))
    torch.save(dict(state=net.state_dict(), cfg=dict(zdim=LATENT, width=150)), f"{RUNS}/rmareg_s{a.seed}.pt")
    json.dump(res, open(f"{RESULTS}/rmareg_s{a.seed}.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
