"""Diffusion Policy (Chi et al. 2023, CNN variant) with three context sources and two injection routes.

  z source   : none | oracle (mu_psi(m), learned with the policy; RMA phase 1) | picr (frozen encoder) | rma (adapter, eval only)
  injection  : concat (z appended to the observation condition) | film (its own bounded, zero-init FiLM in every block)
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from common import *

N_DIFF = 100
N_DDIM = 10


# ------------------------------------------------------------------------------------------------ blocks
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=x.device) * -emb)
        emb = x[:, None].float() * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, inp, out, kernel, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(inp, out, kernel, padding=kernel // 2), nn.GroupNorm(n_groups, out), nn.Mish())

    def forward(self, x):
        return self.block(x)


class ZFiLM(nn.Module):
    """h <- (1 + limit tanh(gamma(z))) * h + limit tanh(beta(z)); zero-init so the row starts identical to 'none'."""

    def __init__(self, zdim, dim, limit=1.0):
        super().__init__()
        self.lin = nn.Linear(zdim, 2 * dim); self.limit = limit
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)

    def forward(self, h, z):
        g, b = self.lin(z).chunk(2, -1)
        return h * (1 + self.limit * torch.tanh(g))[..., None] + (self.limit * torch.tanh(b))[..., None]


class CondResBlock(nn.Module):
    def __init__(self, inp, out, cond_dim, kernel=5, n_groups=8, zdim=0):
        super().__init__()
        self.blocks = nn.ModuleList([Conv1dBlock(inp, out, kernel, n_groups), Conv1dBlock(out, out, kernel, n_groups)])
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * out))
        self.zfilm = ZFiLM(zdim, out) if zdim else None
        self.res = nn.Conv1d(inp, out, 1) if inp != out else nn.Identity()
        self.out = out

    def forward(self, x, cond, z=None):
        h = self.blocks[0](x)
        emb = self.cond_encoder(cond).reshape(cond.shape[0], 2, self.out, 1)
        h = emb[:, 0] * h + emb[:, 1]
        if self.zfilm is not None:
            h = self.zfilm(h, z)
        h = self.blocks[1](h)
        return h + self.res(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, input_dim, global_cond_dim, down_dims=(64, 128, 256), dsed=64, kernel=5, n_groups=8, zdim=0):
        super().__init__()
        dims = [input_dim] + list(down_dims)
        self.step_enc = nn.Sequential(SinusoidalPosEmb(dsed), nn.Linear(dsed, 4 * dsed), nn.Mish(), nn.Linear(4 * dsed, dsed))
        cond_dim = dsed + global_cond_dim
        in_out = list(zip(dims[:-1], dims[1:]))
        mid = dims[-1]
        self.mid = nn.ModuleList([CondResBlock(mid, mid, cond_dim, kernel, n_groups, zdim) for _ in range(2)])
        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(in_out):
            last = i >= len(in_out) - 1
            self.down.append(nn.ModuleList([CondResBlock(a, b, cond_dim, kernel, n_groups, zdim),
                                            CondResBlock(b, b, cond_dim, kernel, n_groups, zdim),
                                            nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity()]))
        self.up = nn.ModuleList()
        for i, (a, b) in enumerate(reversed(in_out[1:])):
            last = i >= len(in_out) - 1
            self.up.append(nn.ModuleList([CondResBlock(2 * b, a, cond_dim, kernel, n_groups, zdim),
                                          CondResBlock(a, a, cond_dim, kernel, n_groups, zdim),
                                          nn.ConvTranspose1d(a, a, 4, 2, 1) if not last else nn.Identity()]))
        self.final = nn.Sequential(Conv1dBlock(down_dims[0], down_dims[0], kernel, n_groups), nn.Conv1d(down_dims[0], input_dim, 1))

    def forward(self, sample, t, global_cond, z=None):
        x = sample.transpose(1, 2)
        cond = torch.cat([self.step_enc(t), global_cond], -1)
        hs = []
        for r1, r2, down in self.down:
            x = r1(x, cond, z); x = r2(x, cond, z); hs.append(x); x = down(x)
        for m in self.mid:
            x = m(x, cond, z)
        for r1, r2, up in self.up:
            x = torch.cat([x, hs.pop()], 1); x = r1(x, cond, z); x = r2(x, cond, z); x = up(x)
        return self.final(x).transpose(1, 2)


class BCNet(nn.Module):
    """MSE behaviour cloning: the same inputs, a direct regression of the 16-step chunk."""

    def __init__(self, global_cond_dim, out_steps, out_dim, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(global_cond_dim, hidden), nn.Mish(), nn.Linear(hidden, hidden), nn.Mish(),
                                 nn.Linear(hidden, hidden), nn.Mish(), nn.Linear(hidden, out_steps * out_dim))
        self.shape = (out_steps, out_dim)

    def forward(self, global_cond):
        return self.net(global_cond).reshape(-1, *self.shape)


# ------------------------------------------------------------------------------------------------ diffusion
def cosine_betas(T, s=0.008, max_beta=0.999):
    ts = torch.arange(T + 1, dtype=torch.float64) / T
    ab = torch.cos((ts + s) / (1 + s) * math.pi / 2) ** 2
    betas = 1 - ab[1:] / ab[:-1]
    return betas.clamp(max=max_beta).float()


class Diffusion:
    def __init__(self, T=N_DIFF, device="cuda"):
        self.T = T
        self.betas = cosine_betas(T).to(device)
        self.alphas_cumprod = torch.cumprod(1 - self.betas, 0)

    def add_noise(self, x0, noise, t):
        ab = self.alphas_cumprod[t].view(-1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def ddim_sample(self, eps_fn, shape, n_steps=N_DDIM, device="cuda", generator=None):
        x = torch.randn(shape, device=device, generator=generator)
        ts = torch.linspace(self.T - 1, 0, n_steps).round().long().tolist()
        for i, t in enumerate(ts):
            ab = self.alphas_cumprod[t]
            ab_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)
            eps = eps_fn(x, torch.full((shape[0],), t, device=device, dtype=torch.long))
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x


# ------------------------------------------------------------------------------------------------ policy
class Normalizer:
    """Observations and actions mapped to [-1, 1] by data ranges (actions: p0.5-p99.5 of the demos, so the
    0.1 % saturated expert commands do not squeeze the typical ~6 N action into a sliver of the range)."""

    def __init__(self, obs_lo, obs_hi, act_lo=None, act_hi=None):
        self.lo, self.hi = obs_lo, obs_hi
        self.alo = act_lo if act_lo is not None else torch.full_like(obs_lo[:2], -U_MAX)
        self.ahi = act_hi if act_hi is not None else torch.full_like(obs_lo[:2], U_MAX)

    def obs(self, o):            # (B, T_OBS, 4) -> [-1, 1]
        return 2 * (o - self.lo) / (self.hi - self.lo) - 1

    def act(self, u):            # physical -> [-1, 1]
        return 2 * (u - self.alo) / (self.ahi - self.alo) - 1

    def unact(self, a):
        return (a.clamp(-1, 1) + 1) / 2 * (self.ahi - self.alo) + self.alo

    def state_dict(self):
        return dict(lo=self.lo, hi=self.hi, alo=self.alo, ahi=self.ahi)


class Policy(nn.Module):
    """z_source in {none, oracle, picr}; inject in {concat, film}; arch in {dp, bc}."""

    def __init__(self, z_source="none", inject="film", arch="dp", zdim=LATENT, down_dims=(48, 96, 192)):
        super().__init__()
        self.z_source, self.inject, self.arch, self.zdim = z_source, inject, arch, zdim
        self.has_z = z_source != "none"
        obs_dim = T_OBS * 4
        gcd = obs_dim + (zdim if (self.has_z and inject == "concat") else 0)
        film_z = zdim if (self.has_z and inject == "film") else 0
        if arch == "dp":
            self.net = ConditionalUnet1D(2, gcd, down_dims=down_dims, zdim=film_z)
        else:
            self.net = BCNet(gcd + film_z, T_PRED, 2)   # bc has no FiLM; 'film' degenerates to concat
        self.mu = nn.Sequential(nn.Linear(1, 64), nn.Mish(), nn.Linear(64, zdim)) if z_source == "oracle" else None
        self.register_buffer("z_mean", torch.zeros(zdim)); self.register_buffer("z_std", torch.ones(zdim))

    def oracle_z(self, m):
        mt = (m - 0.5 * (M_TRAIN[0] + M_TRAIN[1])) / (0.5 * (M_TRAIN[1] - M_TRAIN[0]))
        return self.mu(mt.view(-1, 1))

    def cond(self, obs_n, z):
        g = obs_n.reshape(obs_n.shape[0], -1)
        zf = None
        if self.has_z:
            zn = (z - self.z_mean) / self.z_std if self.z_source in ("picr", "rmareg") else z
            if self.inject == "concat" or self.arch == "bc":
                g = torch.cat([g, zn], -1)
            else:
                zf = zn
        return g, zf

    def eps(self, x, t, obs_n, z):
        g, zf = self.cond(obs_n, z)
        return self.net(x, t, g, zf)

    def bc(self, obs_n, z):
        g, _ = self.cond(obs_n, z)
        return self.net(g)
