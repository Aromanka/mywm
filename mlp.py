import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
from hydra.utils import instantiate
from torch.nn.utils import parametrizations


class NormedLinear(nn.Linear):
    """
    Linear layer with LayerNorm, activation, and optionally dropout.
    """

    def __init__(self, *args, dropout=0.0, act=nn.Mish(inplace=True), **kwargs):
        super().__init__(*args, **kwargs)
        self.ln = nn.LayerNorm(self.out_features)
        self.act = act
        self.dropout = nn.Dropout(dropout, inplace=True) if dropout else None

    def forward(self, x):
        x = super().forward(x)
        if self.dropout:
            x = self.dropout(x)
        x = self.ln(x)
        if self.act:
            x = self.act(x)
        return x

    def __repr__(self):
        repr_dropout = f", dropout={self.dropout.p}" if self.dropout else ""
        return (
            f"NormedLinear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}{repr_dropout}, "
            f"act={self.act.__class__.__name__})"
        )


class SimNorm(nn.Module):
    """
    Simplicial normalization.
    Adapted from https://arxiv.org/abs/2204.00616.
    """

    def __init__(self, simnorm_dim):
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x):
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)

    def __repr__(self):
        return f"SimNorm(dim={self.dim})"


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        units: List[int],
        activation_cfg: dict = {"_target_": "torch.nn.Mish", "inplace": True},
        activation_cfg_last: Optional[dict] = None,
        spectral: bool = False,
    ):
        super(MLP, self).__init__()
        self.layer_dims = [input_dim] + units + [output_dim]

        modules = []
        for i in range(len(self.layer_dims) - 1):
            modules.append(nn.Linear(self.layer_dims[i], self.layer_dims[i + 1]))
            if i < len(self.layer_dims) - 2:
                modules.append(nn.LayerNorm(self.layer_dims[i + 1]))
                modules.append(instantiate(activation_cfg))

        if spectral:
            modules[-1] = spectral_norm(modules[-1])

        if activation_cfg_last:
            modules.append(activation_cfg_last)

        self.model = nn.Sequential(*modules)

    def forward(self, x):
        return self.model(x)


class SpectralNormLinear(nn.Module):
    """
    Linear layer with LayerNorm, activation, and optionally dropout.
    """

    def __init__(
        self, in_features, out_features, dropout=0.0, act=None, layer_norm=True
    ):
        super(SpectralNormLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        linear_layer = nn.Linear(in_features, out_features)
        if layer_norm:
            self.layer_norm = True
            self.ln = nn.LayerNorm(self.out_features)
        else:
            self.layer_norm = False
        # Apply spectral normalization
        self.linear = parametrizations.spectral_norm(linear_layer)
        self.act = act
        self.dropout = nn.Dropout(dropout, inplace=True) if dropout else None

    def forward(self, x):
        x = self.linear(x)
        if self.dropout:
            x = self.dropout(x)
        if self.layer_norm:
            x = self.ln(x)
        if self.act:
            x = self.act(x)
        return x

    def __repr__(self):
        repr_dropout = f", dropout={self.dropout.p}" if self.dropout else ""
        repr_act = f"{self.act.__class__.__name__}" if self.act else ""
        return (
            f"SpectralNormLinear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}{repr_dropout}, "
            f"act={repr_act})"
        )


LAYERS = {
    "linear": nn.Linear,
    "normedlinear": NormedLinear,
    "spectralnormlinear": SpectralNormLinear,
}


def mlp(in_dim, mlp_dims, out_dim, last_layer, last_layer_kwargs, dropout=0.0):
    """
    Basic building block of TD-MPC2.
    MLP with LayerNorm, Mish activations, and optionally dropout.
    """
    if isinstance(mlp_dims, int):
        mlp_dims = [mlp_dims]
    dims = [in_dim] + mlp_dims + [out_dim]
    mlp = nn.ModuleList()
    for i in range(len(dims) - 2):
        mlp.append(NormedLinear(dims[i], dims[i + 1], dropout=dropout * (i == 0)))

    layer_cls = LAYERS[last_layer.lower()]
    mlp.append(layer_cls(dims[-2], dims[-1], **last_layer_kwargs))
    return nn.Sequential(*mlp)


import torch
import torch.nn as nn

class DenseTransformer(nn.Module):
    def __init__(self, in_dim, out_dim, d_model=256, n_head=8, num_layers=4, num_tokens=8, dropout=0.1):
        """
        Args:
            in_dim: 输入维度 (obs_dim + pred_dim * 2 + metadata_dim)
            out_dim: 输出维度 (pred_dim)
            d_model: 内部特征维度，越大拟合能力越强
            n_head: 注意力头数
            num_layers: Transformer 层数
            num_tokens: 将输入向量扩展成的伪序列长度（类似 ViT 的 Patch 数量）
        """
        super().__init__()
        
        # 1. Input Projection: 将平坦输入映射为 [Batch, num_tokens, d_model] 的序列
        # 这相当于把特征“升维”并拆分为多个关注点
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, num_tokens * d_model),
            nn.LayerNorm(num_tokens * d_model),
            nn.GELU()
        )

        # 2. Learnable Positional Embedding: 给潜在序列增加位置信息
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        
        # 3. Transformer Encoder
        # batch_first=True 确保输入格式为 [Batch, Seq, Feature]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_head, 
            dim_feedforward=d_model * 4, 
            dropout=dropout, 
            activation='gelu',
            batch_first=True,
            norm_first=True # Pre-LN 结构，更适合深层网络训练
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Output Projection: 将序列展平并映射回目标维度
        self.output_norm = nn.LayerNorm(num_tokens * d_model)
        self.head = nn.Linear(num_tokens * d_model, out_dim)

        # 初始化
        self._init_weights()

    def _init_weights(self):
        # 简单的初始化策略，保证初始输出比较平滑
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        # x: [Batch, in_dim]
        batch_size = x.shape[0]
        
        # 投影并重塑为序列: [Batch, num_tokens * d_model] -> [Batch, num_tokens, d_model]
        x = self.input_proj(x)
        x = x.view(batch_size, self.num_tokens, self.d_model)
        
        # 加上位置编码
        x = x + self.pos_embed
        
        # Transformer 处理
        x = self.transformer(x)
        
        # 展平: [Batch, num_tokens, d_model] -> [Batch, num_tokens * d_model]
        x = x.reshape(batch_size, -1)
        
        # 最终输出
        x = self.output_norm(x)
        pred = self.head(x)
        return pred

class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),  # 平滑激活函数，比 ReLU 更适合拟合曲线
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # 残差连接：输入直接加到输出上，允许梯度无损传播
        return x + self.net(x)

class DeepResNet(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=512, num_blocks=6, dropout=0.1):
        """
        Args:
            in_dim: 输入维度
            out_dim: 输出维度
            hidden_dim: 隐藏层宽度 (建议 512 或 1024)
            num_blocks: 残差块数量 (深度 = 2 + 2 * num_blocks 层)
            dropout: 防止过拟合
        """
        super().__init__()
        
        # 1. Input Projection: 升维到隐藏层
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU()
        )
        
        # 2. Residual Blocks: 深层特征提取
        blocks = [ResBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        self.backbone = nn.Sequential(*blocks)
        
        # 3. Output Head: 映射回输出维度
        self.head = nn.Linear(hidden_dim, out_dim)
        
        # === 关键：初始化控制 ===
        self._init_weights()

    def _init_weights(self):
        # 默认使用 Xavier / Kaiming 初始化主体网络
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # === 特殊处理：控制输出初始值在 0 附近，但不限制范围 ===
        # 将最后一层的权重初始化为极小值 (Near-Zero Initialization)
        # 这保证了初始预测接近 0，但梯度更新后可以变成任意大的值
        nn.init.uniform_(self.head.weight, -1e-4, 1e-4)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.backbone(x)
        pred = self.head(x)
        return pred