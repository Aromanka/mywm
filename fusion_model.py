# adapted from TDMPC2 repository but modified to support
# differentiating through reward two hot inversion
# https://github.com/nicklashansen/tdmpc2/

import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import SimNorm, mlp, DenseTransformer
from utils.load_wm import load_world_model


def infer_wm(wm, cgm_input, act_input):
    z = wm.encode(None, cgm_input)
    pred_raw = wm.predict(z, act_input, cgm_input.shape[0])
    pred = pred_raw[:,:,0]
    return pred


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
        # num_features = 2
    ):
        super().__init__()
        input_dim = obs_dim * 2 + pred_dim * 2 + metadata_dim
        print(f"[DEBUG-------------] input_dim={input_dim}")

        # 替换为 Transformer
        # d_model=256 和 num_layers=4 提供了比原 MLP 强得多的表达能力
        self._predict = DenseTransformer(
            in_dim=input_dim,
            out_dim=pred_dim,
            d_model=256,      # 内部宽度，可根据显存调整 (128, 256, 512)
            n_head=8,         # 注意力头数
            num_layers=4,     # 深度，建议 3-6 层
            num_tokens=24,     # 将输入拆解为 8 个潜在特征 Token 进行交互
            dropout=0.1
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
        batch_size = obs.shape[0]
        with torch.no_grad():
            fwm_obs = infer_wm(self.fwm, obs, act_fd)
            ewm_obs = infer_wm(self.ewm, obs, act_ex)
        # print(f"obs = {obs.shape}")
        obs = obs.view(batch_size, -1)
        combined = torch.cat([obs, fwm_obs, ewm_obs, metadata], dim=1)
        batch_size = obs.shape[0]
        z = combined.view(batch_size, -1)
        return fwm_obs, ewm_obs, self._predict(z)
