# World Model 数据准备工具

这个目录包含将自定义 JSONL 数据转换为 World Model 训练格式的完整工具链。

## 快速开始

### 1. 转换 JSONL 数据到训练格式

```bash
cd mywm
bash convert_jsonl_to_pt.sh
```

这会读取 `data/xlife.jsonl` 并生成 `encoded_data/dataset.pt`。

### 2. 检查生成的数据

```bash
python check_dataset.py --input encoded_data/dataset.pt
```

带可视化：
```bash
python check_dataset.py --input encoded_data/dataset.pt --plot
```

### 3. 在训练中使用

```python
# 在 PWM 训练脚本中
agent.pretrain_wm("encoded_data/dataset.pt", num_iters=1000)
```

---

## 核心文件说明

### 数据转换

- **`convert_jsonl_to_dataset.py`**: 主转换脚本
  - 从 JSONL（每行一个完整轨迹）→ 训练用的 TensorDict
  - 支持自定义时间窗口、chunk 大小等参数

- **`convert_jsonl_to_pt.sh`**: 快速执行脚本
  - 默认参数：chunk=256, stride=256, future_window=180分钟

- **`prepare_long_trajectories.py`**: 通用的长轨迹切块工具
  - 可用于任意格式的 `(obs_long, action_long, reward_long)` 数据

### 数据检查

- **`check_dataset.py`**: 全面的数据集验证工具
  - 检查形状、数据质量（NaN/Inf）、统计分布
  - 验证 observation padding、action 稀疏性、reward 分布
  - 可选生成可视化图表

### 文档

- **`DATA_FORMAT.md`**: 数据格式详细规范
  - episode 结构、字段要求、对齐规则
  - 适用于从零开始准备数据

- **`MEAL_AS_ACTION.md`**: 具体实现说明
  - 餐食→action 的映射
  - 时间对齐逻辑
  - 未来 CGM 窗口设计
  - reward 评分函数

- **`LOADING_DATASET.md`**: PyTorch 2.6+ 加载兼容性
  - 解决 `weights_only` 相关错误

---

## 数据流水线

```
JSONL 文件 (一行 = 一条完整轨迹)
    ↓
[convert_jsonl_to_dataset.py]
    ↓
长轨迹 (obs_long, action_long, reward_long)
    ↓
[chunk_long_trajectory_to_episodes]
    ↓
Episodes (N, T, ...) 固定长度 chunk
    ↓
保存为 .pt (TensorDict)
    ↓
[check_dataset.py] 验证
    ↓
训练 (PWM.pretrain_wm)
```

---

## 自定义参数

### 修改时间窗口

```bash
python convert_jsonl_to_dataset.py \
    --input-jsonl data/xlife.jsonl \
    --output-pt encoded_data/dataset.pt \
    --chunk-transitions 256 \
    --stride 256 \
    --future-window-minutes 120  # 改为2小时
```

### 修改 chunk 大小

```bash
python convert_jsonl_to_dataset.py \
    ... \
    --chunk-transitions 512 \  # 更长的 episode
    --stride 256               # 步长保持不变（重叠）
```

### 修改 state/action 编码

编辑 `convert_jsonl_to_dataset.py`：
- `build_future_cgm_window()`: 修改 observation 向量
- `action_vector_from_meal()`: 修改 action 向量
- `evaluate_single_glucose()`: 修改 reward 函数

---

## 输出数据格式

```python
dataset = {
    'obs': (N, T, STATE_DIM),     # 例：(2113, 257, 38)
    'action': (N, T, ACTION_DIM), # 例：(2113, 257, 13)
    'reward': (N, T),             # 例：(2113, 257)
}
```

- **N**: episode 数量
- **T**: 时间步长 = `chunk_transitions + 1`
- **STATE_DIM**: 未来 CGM 窗口大小（自动推断）
- **ACTION_DIM**: 13（nutrition 向量维度）

---

## 常见问题

### Q: 加载数据时出现 `_pickle.UnpicklingError`？

**A**: PyTorch 2.6+ 需要显式设置 `weights_only=False`：

```python
dataset = torch.load("encoded_data/dataset.pt", weights_only=False)
```

详见 `LOADING_DATASET.md`。

### Q: 如何验证数据是否正确？

**A**: 使用检查脚本：

```bash
python check_dataset.py --input encoded_data/dataset.pt --plot
```

### Q: reward 应该是什么范围？

**A**: 当前使用血糖质量评分 [0, 1]：
- 1.0 = 最优（glucose = 5.0 mmol/L）
- 0.0 = 不健康（glucose < 3.9 或 > 7.8 mmol/L）

### Q: 为什么 action 很稀疏（大部分为 0）？

**A**: 正常现象。每个 episode 只有少数时间步有餐食（B/L/D），大部分时间步没有进食。

### Q: 如何调整 episode 长度？

**A**: 修改 `--chunk-transitions` 参数。建议 ≥ 训练时的 `horizon` 参数。

---

## 依赖

```bash
# 必需
pip install torch tensordict

# 可选（用于可视化）
pip install matplotlib
```

---

## 示例：完整数据准备流程

```bash
# 1. 转换数据
bash convert_jsonl_to_pt.sh

# 2. 检查数据（带可视化）
python check_dataset.py --input encoded_data/dataset.pt --plot

# 3. 查看统计
# 输出会显示：
# - 形状信息
# - 数据质量（NaN/Inf）
# - observation padding 情况
# - action 分布（餐食事件）
# - reward 分布（血糖质量）

# 4. 用于训练（在主项目目录）
python scripts/train_dflex.py \
    general.pretrain=mywm/encoded_data/dataset.pt \
    general.pretrain_steps=1000
```

---

## 参考

- 字段说明：`data/字段解释_v16.json`
- 原始训练代码：`../src/pwm/algorithms/pwm.py`
- World Model 实现：`world_model.py`

