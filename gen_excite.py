"""Excitation data for PICR pretraining: m is the ONLY per-episode constant.

Input = a noisy regulator toward random waypoints with a random mass belief and random gains that are
RESAMPLED EVERY 20 STEPS (so InfoNCE's episode positives can only agree on m), plus white noise.
States stay in the task's range; actions carry no per-episode style that could stand in for m.
"""
import numpy as np
from common import *
import sim

N_EP, T = 1000, T_TOTAL


def main(seed=7, mrange=M_TRAIN, n_ep=N_EP, tag=""):
    rng = np.random.default_rng(seed)
    m = rng.uniform(*mrange, n_ep)
    env = sim.Batch(m, seed, start_std=0.3)
    env.p += np.array([0.0, 1.0])  # start around mid-field
    env.v = rng.normal(0, 0.5, (n_ep, 2))
    env.log_p[0], env.log_v[0], env.log_obs[0] = env.p.copy(), env.v.copy(), env.observe()
    for t in range(T):
        if t % 20 == 0:
            wp = rng.uniform([-1.0, -0.5], [1.0, 2.5], (n_ep, 2))
            m_bel = rng.uniform(0.3, 3.0, n_ep)[:, None]
            kp = rng.uniform(2.0, 12.0, (n_ep, 1)); kd = rng.uniform(1.0, 5.0, (n_ep, 1))
        u = m_bel * (GVEC[None] + kp * (wp - env.p) - kd * env.v) + rng.normal(0, 3.0, (n_ep, 2))
        env.step(u)
    a = env.arrays()
    print("excite: |v| p50/p99", np.percentile(np.linalg.norm(a["v"], axis=-1), [50, 99]),
          "p range", a["p"].min((0, 1)), a["p"].max((0, 1)),
          "u_sat", float((np.abs(a["u"]) >= U_MAX - 1e-6).mean()))
    np.savez_compressed(f"{DATA}/excite{tag}.npz", p=a["p"].astype(np.float32), v=a["v"].astype(np.float32),
                        u=a["u"].astype(np.float32), obs=a["obs"].astype(np.float32), m=m.astype(np.float32))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "ood":
        main(seed=8, mrange=(M_TRAIN[1], 4.5), n_ep=300, tag="_ood")
    else:
        main()
