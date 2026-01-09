# adapted from TDMPC2 repository but modified to support
# differentiating through reward two hot inversion
# https://github.com/nicklashansen/tdmpc2/

import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import SimNorm, mlp
from utils.load_wm import load_world_model


def infer_wm(wm, cgm_input, act_input):
    print(f"cgm_input.shape={cgm_input.shape}, act_input.shape={act_input.shape}")
    print(f"cgm_input.device={cgm_input.device}, act_input.device={act_input.device}")
    print(f"wm.device={wm.device}")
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


class FusionModel(nn.Module):
    """
    TD-MPC2 implicit world model architecture.
    Can be used for both single-task and multi-task experiments.
    """

    def __init__(
        self,
        metadata_dim,
        obs_dim,
        action_fd_dim,
        action_ex_dim,
        pred_dim,
        fwm_path,
        ewm_path,
        units,
        predict_units,
        num_features = 2
    ):
        super().__init__()
        self._predict = mlp(
            (pred_dim * 2 + metadata_dim)*num_features,
            units,
            pred_dim,
            last_layer=predict_units["last_layer"],
            last_layer_kwargs=predict_units["last_layer_kwargs"],
        )
        self.apply(weight_init)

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

    def forward(self, obs, act_fd, act_ex, metadata):
        # batch_size = obs.shape[0]
        fwm_obs = infer_wm(self.fwm, obs, act_fd)
        ewm_obs = infer_wm(self.ewm, obs, act_ex)
        meta_unsqueezed = metadata.unsqueeze(-1).expand(-1, -1, 2)
        combined = torch.cat([fwm_obs, ewm_obs, meta_unsqueezed], dim=1)
        batch_size = obs.shape[0]
        z = combined.view(batch_size, -1)
        return self._predict(z)
