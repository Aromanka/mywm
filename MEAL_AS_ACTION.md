# 每顿饭作为一次 Action 的数据对齐说明

## 核心设计

### 1. **Action = 一顿饭（Meal）**
- 每顿饭（"B"=早餐, "L"=午餐, "D"=晚餐）被编码为一个 **13 维 action 向量**
- 向量内容：`total_nutrition = [name, amount, mass, calories, fat, carbs, protein, RDS, SDS, RS, fiber, amylose, amylopectin]`
- 如果一顿饭包含多个 `food_items`，它们的 `total_nutrition` 会被**求和**

### 2. **时间对齐：Meal → CGM 区间**

时间轴结构：
```
obs:    o_0 -------- o_1 -------- o_2 -------- ... -------- o_{M-1}
        [cgm_0]      [cgm_1]      [cgm_2]                   [cgm_{M-1}]
action:      a_0          a_1          a_2        ...    a_{L-1}
reward:      r_0          r_1          r_2        ...    r_{L-1}
```

对齐规则：
- 每个 action `a_i` 代表 **CGM 区间 `[cgm_i, cgm_{i+1})` 内发生的事情**
- 对于在时刻 `t_meal` 吃的一顿饭，找到满足 `cgm_i <= t_meal < cgm_{i+1}` 的区间 `i`
- 把该餐的 nutrition 向量赋值给 `action_long[i]`

**边界情况**：
- 如果同一个 CGM 区间内有多顿饭（极罕见，因为 CGM 采样间隔通常 5-15 分钟，而 B/L/D 间隔数小时），它们的 nutrition 向量会被**累加**
- 实际使用中几乎不会发生，除非 CGM 采样间隔非常大或有特殊的进食模式

### 3. **Observation = 未来时间窗口内的 CGM 序列**
- 每个时刻 `t` 的观测不再是单个 CGM 值，而是**从当前时刻起未来一段时间（默认3小时）内的所有 CGM 值**
- 观测向量：`obs[i] = [cgm_i, cgm_{i+1}, cgm_{i+2}, ..., cgm_{i+k}, -1, -1, ...]`
  - 其中所有 `cgm_{i+j}` 的时间戳满足：`cgm_{i+j}.timestamp < cgm_i.timestamp + future_window_minutes`
  - 如果未来 CGM 点不足（例如轨迹末尾），用 `-1` 填充到固定长度 `STATE_DIM`
- `STATE_DIM` 由数据自动推断：
  - 根据 CGM 采样间隔（中位数）和 `future_window_minutes` 计算
  - 例：5分钟采样 + 180分钟窗口 → STATE_DIM ≈ 36

**为什么这样设计？**
- World model 需要预测"吃这顿饭后血糖会如何变化"
- 提供未来窗口的 CGM 值让模型学习：给定当前状态+动作（meal），预测未来血糖轨迹
- 训练时 loss 会比较"预测的未来 CGM" vs "实际的未来 CGM"

### 4. **Reward 对齐**
- `reward[i]` 对应 action `a_i` 的结果
- 当前占位实现：`reward[i] = cgm_{i+1} - cgm_i`（血糖变化）
- TODO: 替换为你的自定义奖励函数（例如惩罚血糖峰值、奖励平稳）

---

## 数据形状

运行 `bash convert_jsonl_to_pt.sh` 后，输出形状为：
```
obs:    (N, T, STATE_DIM)   # N=episode数, T=257 (chunk_transitions+1)
action: (N, T, 13)          # 13=ACTION_DIM (total_nutrition维度)
reward: (N, T)              # 标量reward
```

其中：
- **N**：从所有 JSONL 记录切出的 episode 总数（例如 2113）
- **T**：每个 episode 的时间长度 = `chunk_transitions + 1`（例如 257）
- **STATE_DIM**：观测维度 = 未来时间窗口内最多能容纳的 CGM 点数
  - 由 `--future-window-minutes`（默认180分钟=3小时）和 CGM 采样间隔决定
  - 例如：CGM 每 5 分钟采样一次，180分钟窗口 ≈ 36 个点
  - 每个观测 = `[cgm_current, cgm_current+5min, cgm_current+10min, ..., -1, -1, ...]`（未来不足部分用 -1 填充）
- **ACTION_DIM (13)**：`total_nutrition` 的标准维度

---

## 如何验证对齐是否正确？

### 方法 1：手动检查一个 episode

```python
import torch

dataset = torch.load("mywm/data/dataset.pt")
# 取第一个 episode
obs = dataset["obs"][0]      # (257, 1)
action = dataset["action"][0]  # (257, 13)
reward = dataset["reward"][0]  # (257,)

# 找到有非零 action 的时间步
meal_timesteps = (action.abs().sum(dim=1) > 0).nonzero(as_tuple=True)[0]
print(f"在以下时间步有餐食: {meal_timesteps.tolist()}")
print(f"对应的 action 向量 (nutrition):\n{action[meal_timesteps]}")
print(f"对应的 obs (cgm_value):\n{obs[meal_timesteps]}")
print(f"对应的 reward (delta_cgm):\n{reward[meal_timesteps]}")
```

**预期**：
- 大部分时间步的 action 是全零（没有进食）
- 只有少数时间步有非零 action（对应 B/L/D）
- 那些时间步的 obs/reward 应该与餐后血糖反应对应

### 方法 2：检查 action 的时间分布

```python
import torch
import matplotlib.pyplot as plt

dataset = torch.load("mywm/data/dataset.pt")
action = dataset["action"]  # (N, T, 13)

# 计算每个时间步有餐食的比例
has_meal = (action.abs().sum(dim=2) > 0).float()  # (N, T)
meal_rate = has_meal.mean(dim=0)  # (T,) 平均每个时间步有多少比例的episode有餐食

plt.plot(meal_rate.numpy())
plt.xlabel("Timestep in chunk")
plt.ylabel("Proportion of episodes with meal")
plt.title("Meal distribution across chunk timesteps")
plt.show()
```

**预期**：
- 如果 chunk_transitions=256（约对应 CGM 采样 5 分钟 × 256 ≈ 21 小时），应该能看到 2-3 个峰（对应 B/L/D 的典型时间）

---

## 如何自定义？

### 调整未来时间窗口长度
修改 bash 脚本 `convert_jsonl_to_pt.sh` 中的 `--future-window-minutes` 参数：

```bash
python convert_jsonl_to_dataset.py \
    --future-window-minutes 120  # 改为2小时（或任意分钟数）\
    ...
```

或者在命令行直接指定：
```bash
bash convert_jsonl_to_pt.sh --future-window-minutes 240  # 4小时
```

**注意**：窗口越长，`STATE_DIM` 越大（更多 CGM 点），模型输入维度也越大。

### 扩展观测向量（添加其他特征）
目前观测只包含未来 CGM 序列。如需添加其他特征（metadata/sleep/steps/hr），需要修改 `build_future_cgm_window` 函数：

```python
def build_future_cgm_window(...):
    vec = torch.full((state_dim,), -1.0, dtype=torch.float32)
    
    # 前 N 个位置：未来 CGM 值
    current_time = cgm_points[current_idx][0]
    window_end_time = current_time + timedelta(minutes=future_window_minutes)
    filled_count = 0
    for i in range(current_idx, len(cgm_points)):
        ...
    
    # 后面的位置：添加其他特征（需调整 state_dim 计算）
    # vec[filled_count] = age
    # vec[filled_count+1] = bmi
    # ...
    return vec
```

### 修改 ACTION_DIM（改变 action 编码方式）
例如，只用前 4 维（mass, calories, fat, carbs）：

```python
ACTION_DIM = 4

def action_vector_from_meal(food_items: List[Dict[str, Any]]) -> torch.Tensor:
    out = torch.zeros(ACTION_DIM, dtype=torch.float32)
    for it in food_items or []:
        tn = it.get("total_nutrition", None)
        if isinstance(tn, list) and len(tn) >= 6:
            out[0] += _safe_float(tn[2])  # mass
            out[1] += _safe_float(tn[3])  # calories
            out[2] += _safe_float(tn[4])  # fat
            out[3] += _safe_float(tn[5])  # carbs
    return out
```

### 修改 Reward 函数
编辑 `build_long_trajectory_from_record` 中的 reward 计算：

```python
# 当前：reward = delta CGM
reward_long = cgm_vals[1:] - cgm_vals[:-1]

# 例：惩罚血糖峰值
delta = cgm_vals[1:] - cgm_vals[:-1]
reward_long = -torch.abs(delta)  # 负的绝对值变化

# 例：综合考虑稳定性和范围
in_range = ((cgm_vals[1:] >= 4.0) & (cgm_vals[1:] <= 7.0)).float()
reward_long = in_range - 0.5 * torch.abs(delta)
```

---

## 已实现的功能

✅ 每顿饭（B/L/D）作为独立的 action event  
✅ action_dim = 13（total_nutrition 标准维度）  
✅ 时间对齐：meal → CGM 区间 → action[i]  
✅ 处理边界情况（多餐同区间、餐前/后 CGM 缺失）  
✅ 固定维度（STATE_DIM/ACTION_DIM），确保所有 episode 可批量训练  
✅ 详细注释说明对齐逻辑和时间轴结构  

---

## 参考文件

- 数据字段说明：`mywm/data/字段解释_v16.json`
- 数据格式要求：`mywm/DATA_FORMAT.md`
- 转换脚本：`mywm/convert_jsonl_to_dataset.py`
- 执行脚本：`mywm/convert_jsonl_to_pt.sh`

