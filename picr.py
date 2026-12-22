"""PICR for a point mass: window -> z -> FiLM-DeLaN (H(z), g(z), c) -> RK4 rollout.

Encoder and core are cdelan's own classes (robot_dof = 2); nothing is reimplemented. The point mass has no
configuration dependence, so the core is evaluated at q = 0 and H, g are functions of z alone -- which makes
m directly readable:  m_H = tr(H)/2,  m_g = g_y / g.  Known viscous drag b enters the equation explicitly.
"""
import torch
from torch import nn
from common import *
from cdelan.models.context import ContextEncoder, ContextOutput, reparameterize
from cdelan.models.delan import DeLaNCore

FEAT = 6
GV = torch.tensor(GVEC, dtype=torch.float32)


def window_features(v, u):
    """v: (B, HIST+1, 2) observed velocities t-12..t;  u: (B, HIST, 2) inputs t-12..t-1  ->  (B, HIST, 6)."""
    a = (v[:, 1:] - v[:, :-1]) / DT
    return torch.cat([v[:, :-1], u, a], -1)


class PICR(nn.Module):
    def __init__(self, latent=LATENT, enc_hidden=256, enc_depth=3, core_hidden=128, film_limit=1.0, film_T=1.0,
                 use_z=True):
        super().__init__()
        self.use_z = use_z
        self.enc = ContextEncoder(HIST * FEAT, enc_hidden, latent, depth=enc_depth) if use_z else None
        self.core = DeLaNCore(2, core_hidden, latent_dim=latent if use_z else None, use_film=use_z,
                              film_depth=2, film_modulation_limit=film_limit, film_temperature=film_T)
        self.register_buffer("f_mean", torch.zeros(1, 1, FEAT))
        self.register_buffer("f_std", torch.ones(1, 1, FEAT))
        self.register_buffer("gv", GV.clone())

    def set_norm(self, feats):
        self.f_mean.copy_(feats.mean((0, 1), keepdim=True))
        self.f_std.copy_(feats.std((0, 1), keepdim=True).clamp_min(1e-6))

    def encode(self, feats, sample=False):
        """feats: (B, HIST, 6) raw -> ContextOutput (mu, logvar, z)."""
        if not self.use_z:
            return ContextOutput(None, None, None)
        x = ((feats - self.f_mean) / self.f_std).reshape(feats.shape[0], -1)
        mu, logvar = self.enc(x)
        z = reparameterize(mu, logvar) if sample else mu
        return ContextOutput(mu, logvar, z)

    def terms(self, v, z):
        q = torch.zeros_like(v)
        t = self.core(q, v, z=z if self.use_z else None)
        return t.H, t.g, t.coriolis

    def accel(self, v, u, z):
        H, g, c = self.terms(v, z)
        rhs = u - B * v - g - c
        return torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)

    def rollout(self, p, v, us, z):
        """RK4 with the input held over each step. us: (B, h, 2) -> p, v: (B, h, 2)."""
        ps, vs = [], []
        for k in range(us.shape[1]):
            u = us[:, k]
            k1p, k1v = v, self.accel(v, u, z)
            k2p, k2v = v + .5 * DT * k1v, self.accel(v + .5 * DT * k1v, u, z)
            k3p, k3v = v + .5 * DT * k2v, self.accel(v + .5 * DT * k2v, u, z)
            k4p, k4v = v + DT * k3v, self.accel(v + DT * k3v, u, z)
            p = p + DT / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            v = v + DT / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            ps.append(p); vs.append(v)
        return torch.stack(ps, 1), torch.stack(vs, 1)

    def mhat(self, z):
        """Mass read straight off the generated terms at rest: (m_H, m_g), each (B,)."""
        H, g, _ = self.terms(torch.zeros(z.shape[0], 2, device=z.device), z)
        return 0.5 * (H[:, 0, 0] + H[:, 1, 1]), g[:, 1] / G


def load_picr(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = PICR(**ck["cfg"]).to(device)
    net.load_state_dict(ck["state"]); net.eval()
    return net, ck
