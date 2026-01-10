import torch
import torch.nn as nn
from utils.dataloader import TorchNormalizer

class CGM_EMB_MODEL(nn.Module):
    def __init__(self, train_cgm_tensor, train_pred_tensor, freeze=False, norm_dim=1):
        """
        初始化模型 - 序列配对与检索预测
        
        Args:
            train_cgm_tensor (torch.Tensor): 训练集 CGM 历史数据 (N, input_dim)，未归一化
            train_pred_tensor (torch.Tensor): 训练集对应的预测目标 (N, pred_len, 1) 
                                              或者 (N, pred_len)，不归一化
            freeze (bool): 是否冻结参数 (Matrix A 和 Pred 库)。默认为 False。
            norm_dim (int): 归一化维度，默认为1（沿序列维度归一化）
        """
        super(CGM_EMB_MODEL, self).__init__()
        
        # -------------------------------------------------------
        # 1. 归一化器
        # -------------------------------------------------------
        self.normalizer = TorchNormalizer(dim=norm_dim)
        
        # -------------------------------------------------------
        # 2. 处理匹配矩阵 A (CGM History)
        # -------------------------------------------------------
        if train_cgm_tensor.dim() != 2:
            raise ValueError("train_cgm_tensor must be 2D (N, input_dim)")
            
        N, input_dim = train_cgm_tensor.shape
        
        # 归一化 CGM 历史数据
        train_cgm_normalized = self.normalizer.normalize(train_cgm_tensor.to(torch.float16))
        
        # 将归一化后的数据转置为 (input_dim, N)，以便进行 X(bs, d) * A(d, N)
        self.A = nn.Parameter(train_cgm_normalized.T) 
        
        # -------------------------------------------------------
        # 3. 处理预测值库 Pred (Prediction Ground Truth)
        # -------------------------------------------------------
        # 检查 N 维度对齐
        if train_pred_tensor.shape[0] != N:
            raise ValueError(f"Batch dimension mismatch: CGM has {N}, Pred has {train_pred_tensor.shape[0]}")
            
        # Pred 不需要转置，保持 (N, pred_len, ...) 结构，方便通过索引提取行
        # 注意：Pred 不进行归一化
        self.Pred = nn.Parameter(train_pred_tensor.to(torch.float16))
        
        # -------------------------------------------------------
        # 4. 冻结逻辑
        # -------------------------------------------------------
        if freeze:
            self.A.requires_grad = False
            self.Pred.requires_grad = False
            
        print(f"Model initialized:")
        print(f"  - Matching Matrix A: {self.A.shape} (input_dim={input_dim}, N={N})")
        print(f"  - Prediction Bank  : {self.Pred.shape}")
        print(f"  - Normalization    : L2 normalization along dim={norm_dim}")

    def forward(self, x):
        """
        前向传播
        Args:
            x (torch.Tensor): 输入 batch，形状为 (bs, input_dim)，未归一化。
        Returns:
            output_pred (torch.Tensor): 检索到的预测曲线，形状 (bs, pred_len, 1)
        """
        # 1. 归一化输入 x
        x_norm = self.normalizer.normalize(x.to(torch.float16))
        
        # 2. 矩阵乘法 (计算相似度)
        # x_norm: (bs, input_dim)
        # A: (input_dim, N)  # A 已经在初始化时归一化
        # scores: (bs, N) -> 每个输入样本与库中 N 条曲线的相似度
        scores = torch.matmul(x_norm, self.A)
        
        # 3. 提取最大相似度的索引
        # best_indices: (bs,)
        best_indices = torch.argmax(scores, dim=1) 
        
        # 4. 检索预测值 (Lookup)
        # 使用 best_indices 从 self.Pred 中选取对应的行
        # self.Pred: (N, pred_len, 1)  # 未归一化
        # output_pred: (bs, pred_len, 1)
        output_pred = self.Pred[best_indices]
        
        return output_pred
