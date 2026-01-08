# adapted from TDMPC2 repository but modified to support
# differentiating through reward two hot inversion
# https://github.com/nicklashansen/tdmpc2/

import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp import SimNorm, mlp
from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer
from layers.TimeDART_EncDec import (
    ChannelIndependence,
    AddSosTokenAndDropLast,
    CausalTransformer,
    Diffusion,
    DenoisingPatchDecoder,
    DilatedConvEncoder,
    ClsEmbedding,
    ClsHead,
    OldClsHead,
    ClsFlattenHead,
    ARFlattenHead,
)
from layers.Fusion import ContextFusion
from layers.Embed import Patch, PatchEmbedding, PositionalEncoding, TokenEmbedding_TimeDART


class FlattenHead(nn.Module):
    def __init__(
        self,
        seq_len: int,
        d_model: int,
        pred_len: int,
        dropout: float,
    ):
        super(FlattenHead, self).__init__()
        self.pred_len = pred_len
        self.flatten = nn.Flatten(start_dim=-2)
        self.forecast_head = nn.Linear(seq_len * d_model, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: [batch_size, num_features, seq_len, d_model]
        :return: [batch_size, pred_len, num_features]
        """
        x = self.flatten(x)  # (batch_size, num_features, seq_len * d_model)
        x = self.forecast_head(x)  # (batch_size, num_features, pred_len)
        x = self.dropout(x)  # (batch_size, num_features, pred_len)
        x = x.permute(0, 2, 1)  # (batch_size, pred_len, num_features)
        return x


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
        cgm_dim,
        action_dim,
        ts_args
    ):
    # ignore action and metadata, only focus on cgm series prediction
        super().__init__()
        self.cgm_dim = cgm_dim
        self.metadata_dim = metadata_dim
        self.action_dim = action_dim
        self.input_len = ts_args.input_len

        # For Model Hyperparameters
        self.d_model = ts_args.d_model
        self.num_heads = ts_args.n_heads
        self.feedforward_dim = ts_args.d_ff
        self.dropout = ts_args.dropout
        self.device = ts_args.device
        self.task_name = ts_args.task_name
        self.pred_len = ts_args.pred_len+ts_args.label_len
        self.use_norm = ts_args.use_norm
        self.channel_independence = ChannelIndependence()


        # Patch
        self.patch_len = ts_args.patch_len
        self.stride = ts_args.stride
        self.patch = Patch(
            patch_len=self.patch_len,
            stride=self.stride,
        )
        self.seq_len = int((self.input_len - self.patch_len) / self.stride) + 1

        # ==== Encoder Part ====
        self.enc_embedding = PatchEmbedding(
            patch_len=self.patch_len,
            d_model=self.d_model,
        )

        self.positional_encoding = PositionalEncoding(
            d_model=self.d_model,
            dropout=self.dropout,
        )

        sos_token = torch.randn(1, 1, self.d_model, device=self.device)
        self.sos_token = nn.Parameter(sos_token, requires_grad=True)

        self.add_sos_token_and_drop_last = AddSosTokenAndDropLast(
            sos_token=self.sos_token,
        )

        # Encoder (Casual Trasnformer)
        self.diffusion = Diffusion(
            time_steps=ts_args.time_steps,
            device=self.device,
            scheduler=ts_args.scheduler,
        )
        self.encoder = CausalTransformer(   # s_{t} -> z_{t}
            d_model=ts_args.d_model,
            num_heads=ts_args.n_heads,
            feedforward_dim=ts_args.d_ff,
            dropout=ts_args.dropout,
            num_layers=ts_args.e_layers,
        )

        # ==== Decoder Part ====
        if self.task_name == "pretrain":
            self.denoising_patch_decoder = DenoisingPatchDecoder(
                d_model=ts_args.d_model,
                num_layers=ts_args.d_layers,
                num_heads=ts_args.n_heads,
                feedforward_dim=ts_args.d_ff,
                dropout=ts_args.dropout,
                mask_ratio=ts_args.mask_ratio,
            )

            self.projection = FlattenHead(
                seq_len=self.seq_len,
                d_model=self.d_model,
                pred_len=ts_args.input_len,
                dropout=ts_args.head_dropout,
            )
        elif self.task_name == "finetune":
            self.dynamics_fusion = ContextFusion(
                act_dim=self.action_dim,
                d_model=self.d_model
            )
            self.dynamics_head = CausalTransformer( # z_{t} -> z_{t+1}
                d_model=ts_args.d_model,
                num_heads=ts_args.n_heads,
                feedforward_dim=ts_args.d_ff,
                dropout=ts_args.dropout,
                num_layers=ts_args.e_layers,
            )

            self.predict_fusion = ContextFusion(
                act_dim=self.action_dim,
                d_model=self.d_model
            )
            self.predict_head = FlattenHead( # z_{t} -> cgm_{t}
                seq_len=self.seq_len,
                d_model=ts_args.d_model,
                pred_len=self.pred_len,
                dropout=ts_args.head_dropout,
            )

        # self.apply(weight_init)
        # zero_([self._predict[-1].weight])

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # def to(self, *args, **kwargs):
    #     """
    #     Overriding `to` method to also move additional tensors to device.
    #     """
    #     super().to(*args, **kwargs)
    #     if self.multitask:
    #         self._action_masks = self._action_masks.to(*args, **kwargs)
    #     return self

    # def train(self, mode=True):
    #     """
    #     Overriding `train` method to keep target Q-networks in eval mode.
    #     """
    #     super().train(mode)
    #     return self
        
    def encode(self, _, x):
        # x = cgm
        batch_size, _, num_features = x.size()

        x = self.channel_independence(x)  # [batch_size * num_features, input_len, 1]
        x = self.patch(x)  # [batch_size * num_features, seq_len, patch_len]
        x = self.enc_embedding(x)  # [batch_size * num_features, seq_len, d_model]
        x = self.positional_encoding(x)  # [batch_size * num_features, seq_len, d_model]
        x = self.encoder(
            x,
            is_mask=False,
        )  # [batch_size * num_features, seq_len, d_model]
        # x = x.reshape(
        #     batch_size, num_features, -1, self.d_model
        # )  # [batch_size, num_features, seq_len, d_model]
        return x

    def next(self, z, a):
        z = self.dynamics_fusion(z, a)
        return self.dynamics_head(z)  # [bs, seq_len, d_model]

    def predict(self, z, a, batch_size):
        # a: [batch_size, act_dim]
        z = self.predict_fusion(z, a)
        _, seq_len, d_model = z.shape   # bs * num_features, seq_len, d_model
        z = z.reshape(batch_size, -1, seq_len, d_model)
        pred = self.predict_head(z) # [bs, pred_len, n_vars]
        # print(f"[DEBUG]: predict out pred = {pred.shape}, pred.min()={pred.min().item()}, pred.max()={pred.max().item()}, pred.mean()={pred.mean().item()}, pred.std()={pred.std().item()}")
        return pred

    def step(self, z, a):
        z_next = self.next(z, a)
        cgm_predict = self.predict(z, a)
        return z_next, cgm_predict

    def pretrain(self, x):
        # pretraining 应该只通过自回归训练z的encoder
        batch_size, input_len, num_features = x.size()

        # Channel Independence
        x = self.channel_independence(x)  # [batch_size * num_features, input_len, 1]
        # Patch
        x_patch = self.patch(x)  # [batch_size * num_features, seq_len, patch_len]

        # For Casual Transformer
        x_embedding = self.enc_embedding(
            x_patch
        )  # [batch_size * num_features, seq_len, d_model]
        x_embedding_bias = self.add_sos_token_and_drop_last(
            x_embedding
        )  # [batch_size * num_features, seq_len, d_model]
        x_embedding_bias = self.positional_encoding(x_embedding_bias)
        x_out = self.encoder(
            x_embedding_bias,
            is_mask=True,
        )  # z = [batch_size * num_features, seq_len, d_model]

        # ===== Decoder Part =====

        # Noising Diffusion
        noise_x_patch, noise, t = self.diffusion(
            x_patch
        )  # [batch_size * num_features, seq_len, patch_len]
        noise_x_embedding = self.enc_embedding(
            noise_x_patch
        )  # [batch_size * num_features, seq_len, d_model]
        noise_x_embedding = self.positional_encoding(noise_x_embedding)

        # For Denoising Patch Decoder
        predict_x = self.denoising_patch_decoder(
            query=noise_x_embedding,
            key=x_out,
            value=x_out,
            is_tgt_mask=True,
            is_src_mask=True,
        )  # [batch_size * num_features, seq_len, d_model]

        # For Decoder
        predict_x = predict_x.reshape(
            batch_size, num_features, -1, self.d_model
        )  # [batch_size, num_features, seq_len, d_model]
        predict_x = self.projection(predict_x)  # [batch_size, input_len, num_features]

        return predict_x

    # def forecast(self, x):
    #     x = self.encode(None, x)
    #     # forecast
    #     x = self.predict_head(x)  # [bs, pred_len, n_vars]
    #     return x

    # def forward(self, batch_x):

    #     if self.task_name == "pretrain":
    #         return self.pretrain(batch_x)
    #     elif self.task_name == "finetune":
    #         dec_out = self.forecast(batch_x)
    #         return dec_out[:, -self.pred_len: , :]
    #     else:
    #         raise ValueError("task_name should be 'pretrain' or 'finetune'")
