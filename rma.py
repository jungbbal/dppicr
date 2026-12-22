"""RMA-style adaptation module (Kumar et al. 2021, released StateHistoryEncoder structure, via rma_baseline)."""
import dataclasses
import torch
from torch import nn
from common import *
from rma_baseline.models.config import RmaCfg
from rma_baseline.models.rma_pred import RmaPredAdapter


class Adapter(nn.Module):
    def __init__(self, zdim=LATENT, width=150):
        super().__init__()
        cfg = RmaCfg()
        cfg = dataclasses.replace(cfg, rma_pred=dataclasses.replace(cfg.rma_pred, embed_dim=width, cnn_channels=width))
        self.core = RmaPredAdapter(cfg, in_dim=6, history_len=HIST)
        self.core.head = nn.Linear(width * cfg.rma_pred.conv_out_steps, zdim)
        self.register_buffer("f_mean", torch.zeros(1, 1, 6)); self.register_buffer("f_std", torch.ones(1, 1, 6))
        self.cfg = dict(zdim=zdim, width=width)

    def set_norm(self, feats):
        self.f_mean.copy_(feats.mean((0, 1), keepdim=True)); self.f_std.copy_(feats.std((0, 1), keepdim=True).clamp_min(1e-6))

    def forward(self, feats):
        return self.core((feats - self.f_mean) / self.f_std)


def load_adapter(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    ad = Adapter(**ck["cfg"]).to(device); ad.load_state_dict(ck["state"]); ad.eval()
    return ad
