# adapted from TDMPC2 repository but modified to support
# differentiating through reward two hot inversion
# https://github.com/nicklashansen/tdmpc2/

import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import SimNorm, mlp
from utils.load_wm import load_world_model


def infer_wm(wm, cgm_input, act_input):
    z = wm.encode(None, cgm_input)
    pred_raw = wm.predict(z, act_input, cgm_input.shape[0])
    return pred_raw


def weight_init(m):
    """Custom weight initialization for TD-MPC2."""
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Embedding):
        nn.init.uniform_(m.weight, -0.02, 0.02)
    elif isinstance(m, nn.ParameterList):
        for i, p in enumerate(m):
            if p.dim() == 3:  # Linear
                nn.init.trunc_normal_(p, std=0.02)  # Weight
                nn.init.constant_(m[i + 1], 0)  # Bias


def zero_(params):
    """Initialize parameters to zero."""
    for p in params:
        p.data.fill_(0)


@torch.jit.script
def symexp(x):
    """
    Symmetric exponential function.
    Adapted from https://github.com/danijar/dreamerv3.
    """
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


DREG_BINS = None


class WorldModel(nn.Module):
    """
    TD-MPC2 implicit world model architecture.
    Can be used for both single-task and multi-task experiments.
    """

    def __init__(
        self,
        metadata_dim,
        fwm_obs_dim,
        ewm_obs_dim,
        pred_dim,
        latent_dim,
        units,
        encoder_units,
        encoder,
        dynamics,
        reward,
        fwm_path,
        ewm_path
    ):
        super().__init__()
        self._encoder = mlp(
            fwm_obs_dim + ewm_obs_dim,
            encoder_units,
            latent_dim,
            last_layer=encoder["last_layer"],
            last_layer_kwargs=encoder["last_layer_kwargs"],
        )
        self._dynamics = mlp(
            latent_dim + metadata_dim,
            units,
            latent_dim,
            last_layer=dynamics["last_layer"],
            last_layer_kwargs=dynamics["last_layer_kwargs"],
        )
        self._predict = mlp(
            latent_dim + metadata_dim,
            units,
            pred_dim,
            last_layer=reward["last_layer"],
            last_layer_kwargs=reward["last_layer_kwargs"],
        )
        self.apply(weight_init)
        zero_([self._reward[-1].weight])

        self.fwm, _ = load_world_model(
            checkpoint_path=fwm_path,
            pred_len=24,
            device="cuda",
        )

        self.ewm, _ = load_world_model(
            checkpoint_path=ewm_path,
            pred_len=24,
            device="cuda",
        )

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def train(self, mode=True):
        super().train(mode)
        return self

    def encode(self, obs, act_fd, act_ex):
        with torch.no_grad():
            fwm_obs = infer_wm(self.fwm, obs, act_fd)
            ewm_obs = infer_wm(self.ewm, obs, act_ex)
        z = torch.cat([fwm_obs, ewm_obs], dim=-1)
        return self._encoder(z)

    def next(self, fwm_obs, ewm_obs, metadata): 
        z = torch.cat([fwm_obs, ewm_obs, metadata], dim=-1)
        return self._dynamics(z)

    def raw_next(self, obs, act_fd, act_ex, metadata): 
        with torch.no_grad():
            fwm_obs = infer_wm(self.fwm, obs, act_fd)
            ewm_obs = infer_wm(self.ewm, obs, act_ex)
        z = torch.cat([fwm_obs, ewm_obs, metadata], dim=-1)
        return self._dynamics(z)

    def predict(self, fwm_obs, ewm_obs, metadata):
        z = torch.cat([fwm_obs, ewm_obs, metadata], dim=-1)
        return self._predict(z)

    def step(self, obs, act_fd, act_ex, metadata):
        with torch.no_grad():
            fwm_obs = infer_wm(self.fwm, obs, act_fd)
            ewm_obs = infer_wm(self.ewm, obs, act_ex)
        z_next = self.next(fwm_obs, ewm_obs, metadata)
        pred = self.predict(fwm_obs, ewm_obs, metadata)
        return z_next, pred
