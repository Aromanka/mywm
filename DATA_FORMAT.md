# World Model 数据格式指南（连续长轨迹 → 可训练的 TensorDict Episodes）

本文档指导你把**连续长轨迹数据（不是 gym 环境）**整理成 `PWM.pretrain_wm` / `Buffer.add_batch` / `compute_wm_loss` **可直接使用**的离线数据文件（`.pt`）。

> 适用范围：当前仓库的训练管线假设你使用的是 `src/pwm/algorithms/pwm.py` 中的 `pretrain_wm()`，以及 `src/pwm/utils/buffer.py` 的 `Buffer`。

---

## 你最终要产出的东西是什么？

- 一个（或多个）通过 `torch.save(...)` 保存的文件：**`TensorDict`**（来自 `tensordict`）。
- 文件内必须包含按 episode 组织的序列数据，最少 3 个 key：`obs`、`action`、`reward`（`term` 可选）。
- 形状必须是 **(N, T, ·)**：`N` 条 episode，每条长度 `T`（尽量固定）。

训练入口会这样加载它：

- `td = torch.load(path).to("cpu")`
- `self.buffer.add_batch(td)`  (会把 episode 打平成 step 并写入 replay buffer)
- 训练时 `obs, act, rew = self.buffer.sample()` 得到长度 `horizon+1` 的子序列，传入 `compute_wm_loss()`。

---

## 关键约束：为什么必须是 episode，而不是一条无限长序列？

ReplayBuffer 使用 `SliceSampler(traj_key="episode")` 按 `episode` 字段来做**连续切片采样**。如果没有 episode 边界或 episode 太长：

- 仍然可行（把整个长轨迹当成 1 个 episode），但会导致：
  - `Buffer.add_batch` 里 `max_eps = capacity // ep_len`，`ep_len` 太大就几乎装不下多少数据。
  - 随机采样切片的多样性下降。

**推荐策略**：把长轨迹切成很多条“短 episode/chunk”，每条长度 `T` 固定且 `T >= horizon + 1`。

---

## 必须有哪些字段？形状/类型是什么？

下面是 `TensorDict` 必须具备的 key（最小集合）：

- `obs`: `float32`，形状 **(N, T, obs_dim)**
- `action`: `float32`，形状 **(N, T, act_dim)**
- `reward`: `float32`，形状 **(N, T)** 或 **(N, T, 1)**
- （可选）`term`: `bool`，形状 **(N, T)**（仅当你的 Buffer 开启 `terminate=True` 才会被用到）

> 注意：`Buffer._prepare_batch()` 会对 `action/reward/term` 做 **[1:]** 裁剪，而 `obs` 不裁剪。

---

## 最容易踩坑的对齐规则（强烈建议按下面方式组织）

### 为什么要在 t=0 放一个“占位”？

`Buffer._prepare_batch()` 的行为是：

- `obs = td["obs"]`（保留 0..T-1）
- `action = td["action"][1:]`
- `reward = td["reward"][1:]`

这意味着 **你存进去的 action/reward 必须整体右移一位**，否则训练时会把 \(a_t, r_t\) 错配到 \(o_t\) 上。

### 推荐的语义定义（最稳妥）

对每个 episode：

- `obs[t]` 表示 \(o_t\)
- `action[t]` 表示从 \(o_{t-1}\) 执行动作得到的 \(a_{t-1}\)（所以 `action[0]` 没有意义）
- `reward[t]` 表示执行 \(a_{t-1}\) 后得到的 \(r_{t-1}\)（所以 `reward[0]` 没有意义）
- 同理可选 `term[t]` 表示执行 \(a_{t-1}\) 后是否终止（`term[0]` 无意义）

因此你应当：

- `action[:, 0] = NaN`（或 0，但 NaN 更能避免误用）
- `reward[:, 0] = NaN`（或 0）
- `obs[:, 0]` 必须是有效的初始观测（**不建议 NaN**）

这样 Buffer 采样后得到：

- `obs`: (horizon+1, B, obs_dim) 对应 \(o_0..o_H\)
- `act`: (horizon, B, act_dim) 对应 \(a_0..a_{H-1}\)
- `rew`: (horizon, B, 1) 对应 \(r_0..r_{H-1}\)

与 `compute_wm_loss()` 的期望严格一致（它要求 `obs.shape[0] == horizon+1`）。

---

## 从“连续长轨迹”切成 episodes：推荐做法

假设你的长轨迹是 transition 序列：

- 观测：`obs_long` 形状 (L+1, obs_dim)
- 动作：`act_long` 形状 (L, act_dim)
- 奖励：`rew_long` 形状 (L,)
- （可选）终止：`term_long` 形状 (L,)  (True 表示该 transition 后终止)

### 选择一个 chunk 长度

定义：

- `H = horizon`（训练里用到的 horizon）
- `K = chunk_transitions`（每个 chunk 含多少个 transition）
- 则每个 episode 的时间长度 `T = K + 1`

要求：

- **必须**：`K >= H`
- 推荐：`K` 取 `4H ~ 20H`，比如 `horizon=32` 时 `K=256` 或 `K=512`

### 如何切片（第 i 个 chunk，从 transition index = s 开始）

- `obs_chunk = obs_long[s : s+K+1]`（长度 K+1）
- `act_chunk = act_long[s : s+K]`（长度 K）
- `rew_chunk = rew_long[s : s+K]`
- （可选）`term_chunk = term_long[s : s+K]`

然后构造 episode（长度 T=K+1）：

- `obs_ep[0:K+1] = obs_chunk`
- `action_ep[0] = NaN`，`action_ep[1:K+1] = act_chunk`
- `reward_ep[0] = NaN`，`reward_ep[1:K+1] = rew_chunk`
- `term_ep[0] = False/0`，`term_ep[1:K+1] = term_chunk`（如使用）

### stride（滑窗步长）

可以有两种典型策略：

- **不重叠切块**：`stride = K`（样本相关性低，数据量较小）
- **重叠滑窗**：`stride < K`（数据量更大，相关性更高；常用 `stride = K//2`）

---

## 如何处理轨迹末尾不够一个 chunk 的部分？

强烈建议：

- **直接丢弃尾巴**（不足 K transitions 的最后一段），避免 padding 产生“伪 transition”污染训练。

如果你必须利用尾巴：

- 只允许 **obs 用最后一个 obs 重复 padding**，action/reward padding 为 0，并额外提供 `mask`（但当前训练代码没有用 mask），因此**不推荐**。

---

## reward bins（`num_bins`）的注意事项

`world_model.py` 里 reward head 的输出维度为：

- `num_bins` 为 `None/0` → 输出 1（标量）
- `num_bins == 1` → 输出 1（但会走 `symexp` 变换的逻辑）
- `num_bins > 1` → 输出 `num_bins`（分类/分桶向量）

而 `compute_wm_loss()` 里 reward loss 是直接做 MSE：`(rew_hat - rew)^2`。

因此：

- 如果你用 **标量 reward**（最简单）：把配置设成 `num_bins: null` 或 `0`，并保存 `reward` 为标量（N,T）或（N,T,1）。
- 如果你用 **分桶 reward（num_bins>1）**：你必须把离线数据里的 `reward` 预处理成 shape (N,T,num_bins) 的向量标签（soft two-hot），否则维度不匹配。

> 目前仓库提供了 “two-hot inverse”（`almost_two_hot_inv`）用于把模型输出解码成标量，但没有提供“把标量编码成 two-hot”的现成工具；若需要分桶训练，建议你在数据预处理阶段实现编码。

---

## 数据质量检查清单（强烈建议做）

- **形状一致**：所有 episode 都是同一个 `T`；如果不一致，你需要先切到固定长度再 stack。
- **obs 不含 NaN/Inf**：`compute_wm_loss` 会 encode `obs[1:]`，obs 里 NaN 会直接污染训练。
- **action/reward 的第 0 位允许 NaN**：因为训练采样会丢掉 `[0]`，但为了安全，仍建议只在 index 0 放 NaN。
- **至少有足够数据**：`N * (T-1)`（transitions 总数）远大于 `batch_size * horizon`，否则采样重复率太高。
- **容量匹配**：`buffer_size` 实际是“step 容量”，`Buffer.add_batch` 会按 `max_eps = capacity // ep_len` 限制可装下的 episode 数。

---

## 推荐文件组织方式

常见做法：

- 每个源数据文件 → 生成一个 `.pt`（一个 TensorDict，包含 N 条 episode）
- 或者按数据量分片：`dataset_part000.pt`, `dataset_part001.pt`, ...

在训练时：

- `general.pretrain` 支持传入单一路径；如果你想传多个，当前 `pretrain_wm` 也支持 list（代码里做了列表包装）。

---

## 配套脚本

仓库建议提供一个脚本把长轨迹转换成上述格式：见 `mywm/prepare_long_trajectories.py`（如果你需要我也可以按你数据的实际字段名适配）。


