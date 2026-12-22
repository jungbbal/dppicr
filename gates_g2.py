"""G2: is m identifiable from one 12-transition window by plain least squares?  m (a + g) = u - b v."""
import json, numpy as np
from common import *


def ls_mass(v_hist, u_hist):
    """v_hist (W, HIST+1, 2), u_hist (W, HIST, 2) -> (W,)"""
    a = (v_hist[:, 1:] - v_hist[:, :-1]) / DT
    y = (u_hist - B * v_hist[:, :-1]).reshape(len(v_hist), -1)
    x = (a + GVEC[None, None]).reshape(len(v_hist), -1)
    return (x * y).sum(1) / (x * x).sum(1).clip(1e-9)


def r2(est, m):
    return 1 - ((est - m) ** 2).sum() / ((m - m.mean()) ** 2).sum()


def main():
    out = {}
    for name in ("demos", "excite"):
        d = np.load(f"{DATA}/{name}.npz"); m = d["m"]
        ts = np.arange(HIST, T_TOTAL, 7)
        idx_hv = ts[:, None] + np.arange(-HIST, 1)[None]; idx_hu = ts[:, None] + np.arange(-HIST, 0)[None]
        mm = np.repeat(m, len(ts))
        for src, v in (("true_v", d["v"]), ("noisy_v", d["obs"][..., 2:4])):
            est = ls_mass(v[:, idx_hv].reshape(-1, HIST + 1, 2), d["u"][:, idx_hu].reshape(-1, HIST, 2))
            out[f"{name}/{src}"] = dict(r2=float(r2(est, mm)), mae=float(np.abs(est - mm).mean()), median_abs_err=float(np.median(np.abs(est - mm))))
    print(json.dumps(out, indent=1)); json.dump(out, open(f"{RESULTS}/gates_G2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
