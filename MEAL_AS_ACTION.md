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

### 4. **Reward = 血糖质量评分**
- `reward[i]` 对应 action `a_i` 的结果，即执行该餐后的血糖质量
- **评分规则**（基于临床指南）：
  - `glucose == 5.0 mmol/L` → reward = **1.0**（最优）
  - `glucose ∈ [3.9, 5.0)` → reward 从 0 线性增长到 1
  - `glucose ∈ (5.0, 7.8]` → reward 从 1 线性下降到 0
  - `glucose < 3.9` 或 `> 7.8` → reward = **0.0**（低血糖或高血糖）
  
- **为什么这样设计？**
  - 鼓励模型学习"能让血糖保持在健康范围内的饮食策略"
  - 临床参考：空腹血糖 3.9-5.6 mmol/L，餐后血糖应 < 7.8 mmol/L
  - 最佳目标值 5.0 mmol/L 平衡了低血糖风险和高血糖风险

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

# 注意：PyTorch 2.6+ 需要显式设置 weights_only=False
# （因为 TensorDict 不在默认安全列表中，但这是你自己生成的数据，可以信任）
dataset = torch.load("mywm/data/dataset.pt", weights_only=False)

# 取第一个 episode
obs = dataset["obs"][0]      # (257, 38) - 包含未来CGM窗口
action = dataset["action"][0]  # (257, 13)
reward = dataset["reward"][0]  # (257,)

# 找到有非零 action 的时间步
meal_timesteps = (action.abs().sum(dim=1) > 0).nonzero(as_tuple=True)[0]
print(f"在以下时间步有餐食: {meal_timesteps.tolist()}")
print(f"对应的 action 向量 (nutrition):\n{action[meal_timesteps]}")

# 查看餐后的血糖质量奖励
print(f"\n餐后的血糖质量奖励 (0=不健康, 1=最优):")
for t in meal_timesteps:
    # obs[t] 包含从 t 开始的未来 CGM 序列
    future_cgm = obs[t][obs[t] != -1]  # 去掉 padding
    print(f"  时间步 {t}: reward={reward[t]:.3f}, 餐后即时CGM={future_cgm[1]:.2f} (若有)")
```

**预期**：
- 大部分时间步的 action 是全零（没有进食）
- 只有少数时间步有非零 action（对应 B/L/D）
- reward 值应该反映餐后血糖质量：
  - 接近 1.0：血糖接近 5.0 mmol/L（健康）
  - 接近 0.0：血糖偏离健康范围（< 3.9 或 > 7.8）

### 方法 2：检查 action 的时间分布

```python
import torch
import matplotlib.pyplot as plt

dataset = torch.load("mywm/data/dataset.pt", weights_only=False)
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
当前使用血糖质量评分（定义在 `evaluate_single_glucose` 函数）。如需自定义，修改 `mywm/convert_jsonl_to_dataset.py`：

```python
# 当前：基于血糖质量评分（5.0 最优）
def evaluate_single_glucose(glucose: float) -> float:
    if glucose < 3.9 or glucose > 7.8:
        return 0.0
    elif glucose < 5.0:
        return 1.0 - (5.0 - glucose) / (5.0 - 3.9)
    else:
        return 1.0 - (glucose - 5.0) / (7.8 - 5.0)

# 例：如果你想改为"惩罚血糖变化"
def evaluate_single_glucose(glucose: float) -> float:
    # 返回负的变化量（需要访问前一个 CGM 值，需修改函数签名）
    pass

# 例：如果你想用"时间在范围内"（TIR）的概念
def evaluate_single_glucose(glucose: float) -> float:
    return 1.0 if 3.9 <= glucose <= 7.8 else 0.0

# 例：如果你想区分低血糖和高血糖的惩罚
def evaluate_single_glucose(glucose: float) -> float:
    if glucose < 3.9:
        return -1.0  # 低血糖严重惩罚
    elif glucose > 10.0:
        return -0.5  # 高血糖中度惩罚
    elif 3.9 <= glucose <= 7.8:
        return 1.0   # 健康范围
    else:
        return 0.0   # 轻微偏高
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

