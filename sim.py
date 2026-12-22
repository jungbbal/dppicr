"""Batched 2-D point mass under gravity with viscous drag and input saturation.

Exact zero-order-hold discretization per axis (the plant is linear in the state for a fixed m):
    k = b/m,  a = u/m - g_axis
    v' = a/k + (v - a/k) e^{-k dt}
    x' = x + (a/k) dt + (v - a/k)(1 - e^{-k dt}) / k
"""
import numpy as np
from common import *


def step_exact(p, v, u, m, dt=DT):
    """p, v, u: (N, 2); m: (N,). Returns p', v' after dt under the clipped input."""
    u = np.clip(u, -U_MAX, U_MAX)
    m = np.asarray(m, dtype=np.float64).reshape(-1, 1)
    k = B / m
    a = u / m - GVEC[None, :]
    e = np.exp(-k * dt)
    ak = a / k
    v2 = ak + (v - ak) * e
    p2 = p + ak * dt + (v - ak) * (1.0 - e) / k
    return p2, v2


def collides(p):
    return np.linalg.norm(p - OBS_C[None, :], axis=1) < OBS_R


class Batch:
    """N independent episodes stepped together. Observations are noisy; the plant is exact."""

    def __init__(self, m, seed, start_std=START_STD):
        self.n = len(m)
        self.m = np.asarray(m, dtype=np.float64).copy()
        self.rng = np.random.default_rng(seed)
        self.p = START[None, :] + self.rng.normal(0, start_std, (self.n, 2))
        self.v = np.zeros((self.n, 2))
        self.t = 0
        self.collided = np.zeros(self.n, bool)
        self.log_p, self.log_v, self.log_u, self.log_obs, self.log_m = [self.p.copy()], [self.v.copy()], [], [self.observe()], []

    def observe(self):
        return np.concatenate([self.p + self.rng.normal(0, NOISE_POS, (self.n, 2)),
                               self.v + self.rng.normal(0, NOISE_VEL, (self.n, 2))], 1)

    def step(self, u):
        u = np.clip(np.asarray(u, dtype=np.float64), -U_MAX, U_MAX)
        pm, _ = step_exact(self.p, self.v, u, self.m, DT / 2)      # mid-step collision check
        p2, v2 = step_exact(self.p, self.v, u, self.m)
        live = ~self.collided                                        # an episode ends (freezes) at its collision
        self.p[live], self.v[live] = p2[live], v2[live]
        self.collided |= collides(pm) | collides(self.p)
        self.t += 1
        self.log_u.append(u.copy()); self.log_m.append(self.m.copy())
        self.log_p.append(self.p.copy()); self.log_v.append(self.v.copy())
        self.log_obs.append(self.observe())
        return self.log_obs[-1]

    def warmup(self, noise_std=2.0, kp=30.0, kd=10.0):
        """WARMUP steps of a model-free hold at the start position with the NOMINAL mass belief,
        u = M_NOM (g yhat + kp (p0 - p) - kd v) + noise.  Identical for every row; its drift
        (|offset| <= g |m/M_NOM - 1| / kp ~ 0.2 m) is what the first context window sees."""
        p0 = self.p.copy()
        for _ in range(WARMUP):
            u = M_NOM * (GVEC[None, :] + kp * (p0 - self.p) - kd * self.v) + self.rng.normal(0, noise_std, (self.n, 2))
            self.step(u)

    def result(self):
        d = np.linalg.norm(self.p - GOAL[None, :], axis=1)
        s = np.linalg.norm(self.v, axis=1)
        return dict(final_err=d, final_speed=s, collided=self.collided,
                    success=(d < SUCC_POS) & (s < SUCC_VEL) & ~self.collided,
                    success_loose=(d < SUCC_POS_LOOSE) & (s < SUCC_VEL * 2) & ~self.collided)

    def arrays(self):
        return dict(p=np.stack(self.log_p, 1), v=np.stack(self.log_v, 1), u=np.stack(self.log_u, 1),
                    obs=np.stack(self.log_obs, 1), m=np.stack(self.log_m, 1))

    def side(self):
        """Which side of the obstacle each trajectory passed: -1 left, +1 right, 0 never crossed y=1."""
        p = np.stack(self.log_p, 1)
        out = np.zeros(self.n, int)
        for i in range(self.n):
            idx = np.where(p[i, :, 1] >= OBS_C[1])[0]
            if len(idx):
                out[i] = 1 if p[i, idx[0], 0] > 0 else -1
        return out
