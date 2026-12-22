"""NMPC expert that knows m (casadi / ipopt). One solver per process; warm-started every step.

Multiple shooting over N steps with the plant's exact ZOH discretization, input box, and the circular
obstacle inflated by OBS_MARGIN. The left/right mode is chosen once per episode and enters only through
the first initial guess (a bend through (side*0.6, 1.0)); the warm start keeps the local optimum there.
"""
import numpy as np
import casadi as ca
from common import *

N_HOR = 30
W_P, W_V, W_U, W_T = 1.0, 0.1, 1e-3, 10.0
V_MAX = 3.0            # per-axis speed box: keeps the inter-node motion inside the planning margin
import os
W_DU = float(os.environ.get("EXPERT_W_DU", "0.0"))   # input-rate penalty (0 = the original expert); a smooth expert is easier to imitate


class Expert:
    def __init__(self):
        self.opti = opti = ca.Opti()
        self.X = opti.variable(4, N_HOR + 1)
        self.U = opti.variable(2, N_HOR)
        self.x0 = opti.parameter(4)
        self.m = opti.parameter()
        k = B / self.m
        e = ca.exp(-k * DT)
        cost = 0
        opti.subject_to(self.X[:, 0] == self.x0)
        for i in range(N_HOR):
            p, v, u = self.X[0:2, i], self.X[2:4, i], self.U[:, i]
            a = u / self.m - ca.DM(GVEC)
            ak = a / k
            v2 = ak + (v - ak) * e
            p2 = p + ak * DT + (v - ak) * (1 - e) / k
            opti.subject_to(self.X[0:2, i + 1] == p2)
            opti.subject_to(self.X[2:4, i + 1] == v2)
            opti.subject_to(opti.bounded(-U_MAX, u, U_MAX))
            opti.subject_to(opti.bounded(-V_MAX, self.X[2:4, i + 1], V_MAX))
            d = self.X[0:2, i + 1] - ca.DM(OBS_C)
            opti.subject_to(ca.dot(d, d) >= (OBS_R + OBS_MARGIN) ** 2)
            dp = self.X[0:2, i + 1] - ca.DM(GOAL)
            cost += W_P * ca.dot(dp, dp) + W_V * ca.dot(self.X[2:4, i + 1], self.X[2:4, i + 1]) + W_U * ca.dot(u, u)
            if W_DU > 0 and i > 0:
                du = u - self.U[:, i - 1]; cost += W_DU * ca.dot(du, du)
        dp = self.X[0:2, -1] - ca.DM(GOAL)
        cost += W_T * (ca.dot(dp, dp) + ca.dot(self.X[2:4, -1], self.X[2:4, -1]))
        opti.minimize(cost)
        opti.solver("ipopt", {"print_time": 0, "ipopt.print_level": 0, "ipopt.max_iter": 300,
                              "ipopt.tol": 1e-6, "ipopt.acceptable_tol": 1e-4, "ipopt.sb": "yes"})
        self.prev_X = self.prev_U = None
        self.fails = 0

    def reset(self, x0, side):
        """Initial guess: a bend through (side*0.6, 1.0) toward the goal, zero velocity, hover input."""
        s = np.linspace(0, 1, N_HOR + 1)
        bend = np.array([side * 0.6, 1.0])
        p = ((1 - s) ** 2)[:, None] * x0[:2][None] + (2 * s * (1 - s))[:, None] * bend[None] + (s ** 2)[:, None] * GOAL[None]
        X = np.zeros((4, N_HOR + 1)); X[0:2] = p.T
        X[2:4, :-1] = np.clip(np.diff(p, axis=0).T / DT, -V_MAX, V_MAX)
        self.prev_X, self.prev_U = X, np.tile([[0.0], [M_NOM * G]], (1, N_HOR))

    def act(self, x, m_belief):
        o = self.opti
        o.set_value(self.x0, x); o.set_value(self.m, m_belief)
        o.set_initial(self.X, self.prev_X); o.set_initial(self.U, self.prev_U)
        try:
            sol = o.solve()
            X, U = sol.value(self.X), sol.value(self.U)
        except RuntimeError:
            self.fails += 1
            X, U = o.debug.value(self.X), o.debug.value(self.U)
        # shift for the next warm start
        self.prev_X = np.concatenate([X[:, 1:], X[:, -1:]], 1)
        self.prev_U = np.concatenate([U[:, 1:], U[:, -1:]], 1)
        return np.clip(U[:, 0], -U_MAX, U_MAX)


def run_episode(args):
    """One expert episode. args = (seed, m_true, m_belief, side). Returns the logs + result."""
    import sim
    seed, m_true, m_belief, side = args
    ex = Expert()
    env = sim.Batch([m_true], seed)
    env.warmup()
    ex.reset(np.concatenate([env.p[0], env.v[0]]), side)
    for _ in range(T_POLICY):
        u = ex.act(np.concatenate([env.p[0], env.v[0]]), m_belief)
        env.step(u[None, :])
    r = env.result(); a = env.arrays()
    return dict(seed=seed, m=m_true, m_belief=m_belief, side_req=side, side=int(env.side()[0]),
                success=bool(r["success"][0]), success_loose=bool(r["success_loose"][0]),
                final_err=float(r["final_err"][0]), final_speed=float(r["final_speed"][0]),
                collided=bool(r["collided"][0]), fails=ex.fails,
                u_sat=float((np.abs(a["u"]) >= U_MAX - 1e-6).mean()),
                p=a["p"][0].astype(np.float32), v=a["v"][0].astype(np.float32),
                u=a["u"][0].astype(np.float32), obs=a["obs"][0].astype(np.float32))


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = run_episode((0, 1.0, 1.0, -1))
    print(f"one episode {time.time()-t0:.1f}s  success {r['success']} err {r['final_err']:.3f} side {r['side']} fails {r['fails']} usat {r['u_sat']:.2f}")
    t0 = time.time()
    r = run_episode((1, 3.5, 3.5, 1))
    print(f"3.5kg episode {time.time()-t0:.1f}s  success {r['success']} err {r['final_err']:.3f} side {r['side']} fails {r['fails']} usat {r['u_sat']:.2f}")
    r = run_episode((2, 3.0, 1.0, 1))
    print(f"wrong-mass (believe 1, true 3) success {r['success']} err {r['final_err']:.3f} speed {r['final_speed']:.3f} collided {r['collided']} fails {r['fails']}")
    r = run_episode((3, 0.5, 2.0, -1))
    print(f"wrong-mass (believe 2, true 0.5) success {r['success']} err {r['final_err']:.3f} speed {r['final_speed']:.3f} collided {r['collided']} fails {r['fails']}")
