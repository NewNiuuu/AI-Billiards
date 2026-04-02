# AI 模型与算法抽象手册

> 本文档定义状态空间、动作空间、奖励函数以及模型接入规范。

---

## 1. 状态与动作空间定义

### 1.1 状态空间 (Observation Space)

```python
# Gymnasium Box space
observation_space = Box(
    low=-np.inf,
    high=np.inf,
    shape=(18,),  # 见下方分解
    dtype=np.float32
)

# 状态向量分解 (index: meaning)
# [0:3]   - cue_ball position (x, y, z)
# [3:6]   - cue_ball velocity (vx, vy, vz)
# [6:9]   - target_ball position
# [9:12]  - pocket_0 ~ pocket_5 中心 (取最近的袋口)
# [12]    - cue_angle (0 ~ 2π, normalized to [0, 1])
# [13]    - cue_distance (0 ~ 1)
# [14]    - cue_power (0 ~ 1)
# [15:18] - 预留 (速度方向等特征)
```

### 1.2 动作空间 (Action Space)

```python
# Gymnasium Box space (连续控制)
action_space = Box(
    low=np.array([0, 0, 0, 0]),      # [cue_angle, cue_distance, cue_power, execute]
    high=np.array([1, 1, 1, 1]),
    dtype=np.float32
)

# 离散化版本 (预留)
# action_space = Discrete(8 * 8 * 4)  # 角度×距离×力度
```

### 1.3 动作约束

| 维度 | 最小值 | 最大值 | 说明 |
|------|--------|--------|------|
| cue_angle | 0 | 1 | 映射到 [0, 2π) |
| cue_distance | 0 | 1 | 映射到 [0, 0.5] 米 |
| cue_power | 0 | 1 | 线性映射到击球力度 |
| execute | 0 | 1 | >0.5 时执行击球 |

---

## 2. 奖励函数推导

### 2.1 奖励组成

```
R(s, a, s') = R_goal + R_cue_pocket + R_boundary + R_step + R_timeout
```

### 2.2 各项奖励定义

#### R_goal (目标达成奖励)

$$
R_{goal} = \begin{cases}
+1.0 & \text{目标球进袋} \\
0 & \text{否则}
\end{cases}
$$

#### R_cue_pocket (母球进袋惩罚)

$$
R_{cue} = \begin{cases}
-0.5 & \text{母球进袋（犯规）} \\
0 & \text{否则}
\end{cases}
$$

#### R_boundary (边界碰撞惩罚)

$$
R_{boundary} = \begin{cases}
-0.1 & \text{任何球碰边界} \\
0 & \text{否则}
\end{cases}
$$

#### R_step (步数惩罚)

$$
R_{step} = -0.01 \quad \text{每步}
$$

#### R_timeout (超时惩罚)

$$
R_{timeout} = \begin{cases}
-0.2 & \text{达到最大步数 (max_steps=200)} \\
0 & \text{否则}
\end{cases}
$$

### 2.3 稀疏奖励 vs 密集奖励

| 模式 | 配置键 | 说明 |
|------|--------|------|
| 稀疏 | `sparse_reward=True` | 仅 `R_goal` 和 `R_cue_pocket` |
| 密集 | `sparse_reward=False` | 包含所有奖励项 |

---

## 3. 接入模型记录

### 3.1 模型注册表

| 模型名称 | 算法 | 论文 | 适配版本 | 状态 |
|----------|------|------|----------|------|
| PPO | Proximal Policy Optimization | Schulman et al. 2017 | v0.1 | ✅ 已验证 |
| SAC | Soft Actor-Critic | Haarnoja et al. 2018 | v0.1 | ✅ 已验证 |
| TD3 | Twin Delayed DDPG | Fujimoto et al. 2018 | v0.1 | 🔜 待接入 |
| Rainbow | DQN 变体集 | Hessel et al. 2018 | v0.1 | 🔜 待接入 |

### 3.2 网络架构约定

#### Policy Network (策略网络)

```python
class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim: int = 18, action_dim: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()  # 输出 [-1, 1]
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
```

#### Value Network (价值网络)

```python
class ValueNetwork(nn.Module):
    def __init__(self, obs_dim: int = 18, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
```

### 3.3 训练超参数基准

| 超参数 | PPO | SAC |
|--------|-----|-----|
| learning_rate | 3e-4 | 3e-4 |
| gamma | 0.99 | 0.99 |
| n_steps | 2048 | - |
| batch_size | 64 | 256 |
| hidden_dim | 256 | 256 |
| max_episode_steps | 200 | 200 |

### 3.4 模型保存格式

```
models/
├── ppo/
│   ├── v0.1_policy.pth
│   ├── v0.1_value.pth
│   └── hyperparameters.json
└── sac/
    └── ...
```

---

## 4. Baseline: Random Agent Loop

### 4.1 MDP 循环概述

`main.py` 实现了一个标准的 RL 训练循环基线，演示了 Markov Decision Process (MDP) 的核心交互模式：

```
┌─────────────────────────────────────────┐
│           MDP Validation Loop            │
├─────────────────────────────────────────┤
│                                          │
│   for episode in [1, 2, 3]:              │
│       env.reset() ─────────────────────► obs
│       │                                  │
│       ▼                                  │
│   for step in [1..5]:                    │
│       │                                  │
│       ├─► action = random_sample()       │
│       │                                  │
│       ├─► env.step(action) ────────────► │
│       │       │                          │
│       │       ├─► obs (next state)       │
│       │       ├─► reward (scalar)        │
│       │       ├─► terminated (bool)      │
│       │       └─► truncated (bool)       │
│       │                                  │
│       └─► accumulate episode_reward      │
│                                          │
│   env.close()                            │
└─────────────────────────────────────────┘
```

### 4.2 当前实现细节

**主循环配置**：
- `num_episodes = 3`：运行 3 个完整的 episode
- `max_steps = 5`：每个 episode 最多 5 步（5 次击球）

**动作采样**：
```python
action = env.action_space.sample()  # 均匀随机采样
# action ∈ [-1, 1]²（2维向量）
```

**奖励机制**：
```python
reward = -distance_between_balls  # 鼓励接近目标球
```

### 4.3 随机基线的局限性

当前随机智能体存在以下已知问题：
- **盲目搜索**：不观察状态，动作完全随机
- **无记忆性**：每步独立，不利用历史信息
- **稀疏成功**：碰撞目标球概率极低

### 4.4 运行方法

```bash
cd AI-Billiards
python main.py
```

### 4.5 预期输出示例

```
============================================================
AI-Billiards - Random Agent Validation Loop
============================================================
Configuration: 3 episodes, 5 max steps each
============================================================

------------------------------------------------------------
Episode 1/3
------------------------------------------------------------
  Episode  1 | Step 1/5 | Action: [ 0.3256,  0.0351] | Reward:  -0.6703 | Distance: 0.6703
  Episode  1 | Step 2/5 | Action: [-0.5912, -0.2148] | Reward:  -2.1003 | Distance: 2.1003
  ...
------------------------------------------------------------
Episode 2/3
------------------------------------------------------------
  ...
------------------------------------------------------------
Episode 3/3
------------------------------------------------------------
  ...

============================================================
Training Loop Complete
============================================================
Episode Rewards: ['-4.5231', '-5.1024', '-3.9812']
Average Reward:   -4.5356
============================================================
```

### 4.6 下一步：策略梯度方法

当随机基线验证通过后，可引入策略梯度方法（PPO/SAC）来学习有效策略。详见第 3 章模型接入规范。
