# 如何加载生成的数据集（PyTorch 2.6+ 兼容性说明）

## 问题

PyTorch 2.6+ 将 `torch.load()` 的 `weights_only` 参数默认值从 `False` 改为 `True`，以提高安全性。但这会导致加载包含 `TensorDict` 的文件时出现以下错误：

```
_pickle.UnpicklingError: Weights only load failed. 
Unsupported global: GLOBAL tensordict._reductions._make_td was not an allowed global by default.
```

## 解决方案

### 方案 1：信任源文件（推荐）

如果数据是你自己生成的（通过 `convert_jsonl_to_dataset.py`），可以安全地使用 `weights_only=False`：

```python
import torch

dataset = torch.load("encoded_data/dataset.pt", weights_only=False)
```

**为什么这样是安全的？**
- 这是你自己运行 `mywm/convert_jsonl_to_dataset.py` 生成的文件
- 只包含数据张量（obs/action/reward），没有恶意代码

---

### 方案 2：添加 TensorDict 到安全全局列表（可选）

如果你希望保持 `weights_only=True` 的安全性：

```python
import torch
from tensordict._reductions import _make_td

# 将 TensorDict 反序列化函数添加到安全列表
torch.serialization.add_safe_globals([_make_td])

# 现在可以用默认的 weights_only=True 加载
dataset = torch.load("encoded_data/dataset.pt")
```

---

### 方案 3：使用上下文管理器（临时允许）

```python
import torch
from tensordict._reductions import _make_td

# 在上下文内临时允许 TensorDict
with torch.serialization.safe_globals([_make_td]):
    dataset = torch.load("encoded_data/dataset.pt")
```

---

## 在训练脚本中使用

如果你在 `PWM` 训练管线中加载预训练数据，确保使用正确的加载方式：

```python
# 在 pwm/algorithms/pwm.py 的 pretrain_wm 方法中
def pretrain_wm(self, paths, num_iters, actually_train=True):
    for path in paths:
        print("loading", path)
        # PyTorch 2.6+ 兼容
        td = torch.load(path, weights_only=False).to("cpu")
        ...
```

---

## 验证数据加载成功

```python
import torch

# 加载数据
dataset = torch.load("encoded_data/dataset.pt", weights_only=False)

# 验证形状
print("Keys:", list(dataset.keys()))
print("obs shape:", dataset["obs"].shape)
print("action shape:", dataset["action"].shape)
print("reward shape:", dataset["reward"].shape)

# 预期输出示例：
# Keys: ['obs', 'action', 'reward']
# obs shape: torch.Size([2113, 257, 38])
# action shape: torch.Size([2113, 257, 13])
# reward shape: torch.Size([2113, 257])
```

---

## 参考链接

- [PyTorch 2.6 torch.load 文档](https://pytorch.org/docs/stable/generated/torch.load.html)
- [PyTorch 安全序列化指南](https://pytorch.org/docs/stable/notes/serialization.html#torch.serialization.add_safe_globals)

