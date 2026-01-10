import torch
import torch.nn as nn

class CGM_EMB_MODEL(nn.Module):
    def __init__(self, train_dataset_tensor, freeze=False):
        """
        初始化模型
        Args:
            train_dataset_tensor (torch.Tensor): 训练数据集，形状通常为 (N, input_dim)
                                                 N 为样本数量，input_dim 为序列长度。
            freeze (bool): 是否冻结矩阵 A 不参与后续梯度更新。默认为 False。
        """
        super(CGM_EMB_MODEL, self).__init__()
        
        # 1. 维度检查与转置
        # 用户要求矩阵 A 的维度为 (input_dim * N)，且每一列是一条原始序列。
        # 通常传入的数据集是 (N, input_dim)，所以这里需要转置 (.T)
        if train_dataset_tensor.dim() != 2:
            raise ValueError("Input dataset must be a 2D matrix (N, input_dim)")
            
        N, input_dim = train_dataset_tensor.shape
        
        # 2. 初始化矩阵 A
        # 将数据转置为 (input_dim, N)
        # 使用 nn.Parameter 将其注册为模型参数
        self.A = nn.Parameter(train_dataset_tensor.T.to(torch.float16)) 
        
        # 3. 如果不需要训练微调 A，可以冻结参数
        if freeze:
            self.A.requires_grad = False
            
        print(f"Model initialized with Matrix A shape: {self.A.shape} (input_dim={input_dim}, N={N})")

    def forward(self, x):
        """
        前向传播
        Args:
            x (torch.Tensor): 输入 batch，形状为 (bs, input_dim)
        Returns:
            indices (torch.Tensor): 相似度最高的索引，形状为 (bs, 1)
        """
        # 1. 矩阵乘法 (计算相似度)
        # X: (bs, input_dim)
        # A: (input_dim, N)
        # scores = X * A -> (bs, N)
        # 这里计算的是点积相似度。如果需要余弦相似度，需要先对 x 和 A 进行归一化。
        scores = torch.matmul(x, self.A)
        
        # 2. 提取最大相似度的索引 (Argmax)
        # dim=1 表示在 N 的维度（每一行）找最大值
        best_indices = torch.argmax(scores, dim=1) # 输出形状 (bs,)
        
        # 3. 调整输出维度为 (bs, 1)
        output = best_indices.unsqueeze(1) 
        
        return output
