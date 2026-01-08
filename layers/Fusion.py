import torch
import torch.nn as nn

class ContextFusion(nn.Module):
    def __init__(self, act_dim, d_model):
        super().__init__()
        # 两个投影层，分别用于生成 Scale (缩放) 和 Shift (偏置)
        # 中间可以加一层 ReLU/GELU 增加非线性能力，这里演示最简易有效的 MLP
        self.act_mlp = nn.Sequential(
            nn.Linear(act_dim, d_model * 2), # 同时也映射到 d_model 维度 * 2
            nn.Tanh() # Tanh 把值压缩在 -1 到 1 之间，比较适合做调制
        )
        
    def forward(self, z, a):
        # z: [batch_size*num_features, seq_len, d_model]
        # a: [batch_size, act_dim]
        bsnm, seq_len, d_model = z.shape
        bs, _ = a.shape
        print(f"[DEBUG FUSION] input z = {z.shape}")
        z = z.reshape(bs, bsnm//bs, seq_len, d_model)
        
        # 1. 计算调制参数
        # stats: [batch_size, d_model * 2]
        print(f"[DEBUG FUSION] reshaped z = {z.shape}")
        print(f"[DEBUG FUSION] input a = {a.shape}")
        stats = self.act_mlp(a)
        print(f"[DEBUG FUSION] compute stats = {stats.shape}")
        
        # 2. 拆分为 scale 和 shift
        # split 后 shape 均为: [batch_size, d_model]
        scale, shift = torch.chunk(stats, 2, dim=-1)
        print(f"[DEBUG FUSION] chunk scale = {scale.shape}")
        print(f"[DEBUG FUSION] chunk shift = {shift.shape}")
        
        # 3. 维度扩展以匹配 z (用于广播)
        # 变成 [batch_size, 1, 1, d_model]
        if len(z.shape)==4:
            scale = scale.unsqueeze(1).unsqueeze(1)
            shift = shift.unsqueeze(1).unsqueeze(1)
        elif len(z.shape)==3:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        print(f"[DEBUG FUSION] unsqueeze scale = {scale.shape}")
        print(f"[DEBUG FUSION] unsqueeze shift = {shift.shape}")
        
        # 4. 执行调制融合 (Feature-wise Linear Modulation)
        # 逻辑：历史特征 z 被事件 a 缩放(加权)并偏移
        # 使用 1 + scale 是为了形成残差结构，若 scale 为 0 则保持原样
        z_fused = z * (1 + scale) + shift
        print(f"[DEBUG FUSION] out_z = {z_fused.shape}")
        
        return z_fused