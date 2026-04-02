# 数据流动视角说明书

> 本文档从数据流动视角描述 AI-Billiards 系统中状态、动作、奖励的流转路径。

---

## 1. 核心数据结构

### 1.1 Observation (状态)

当前实现使用简单的特征向量（未来可扩展为图像）：

```python
# 8维 float32 向量
obs = [
    cue_x, cue_y,           # 母球位置 (米)
    cue_vx, cue_vy,         # 母球速度 (m/s)
    obj_x, obj_y,            # 目标球位置 (米)
    obj_vx, obj_vy,          # 目标球速度 (m/s)
]
```

### 1.2 Action (动作)

```python
# 2维 float32 向量，范围 [-1, 1]
action = [dx, dy]  # 归一化冲量方向
# 内部缩放: action * 10.0 -> [0, 20] N*s
```

### 1.3 Reward (奖励)

简化版奖励函数（Phase 1）：

| 奖励项 | 值 | 触发条件 |
|--------|-----|----------|
| `distance` | -d | 两球欧氏距离的负值 (d ∈ [0, ~5]) |

### 1.4 Info (附加信息)

```python
@dataclass
class BilliardsInfo:
    cue_ball_pos: np.ndarray
    target_ball_pos: np.ndarray
    balls_pocketed: int
    foul: bool
    episode_terminate: bool
```

---

## 2. 单次 Step 状态流转 (BilliardsEnv)

```
Agent 输出 action (normalized: [-1, 1]²)
         │
         ▼
┌─────────────────────────────────────┐
│      Action Scaling                  │
│  action_scaled = action * 10.0       │
│  (映射到 [0, 20] N*s 冲量)          │
└─────────────────┬───────────────────┘
                  │
         ▼
┌─────────────────────────────────────┐
│      BilliardsPhysics.apply_impulse()│
│  (向母球施加 x,y 方向的冲量)        │
└─────────────────┬───────────────────┘
                  │
         ▼
┌─────────────────────────────────────┐
│      BilliardsPhysics.step_until_stopped()│
│  (循环调用 PyBullet 物理引擎)       │
│  直到两球速度 < 0.005 m/s           │
└─────────────────┬───────────────────┘
                  │
         ▼
┌─────────────────────────────────────┐
│      BilliardsPhysics.get_state()    │
│  返回 {cue_ball, object_ball}        │
│  每球含: position, velocity,        │
│         orientation, angular_velocity │
└─────────────────┬───────────────────┘
                  │
         ▼
┌─────────────────────────────────────┐
│      Observation Construction        │
│  obs = [cue_x, cue_y, cue_vx,       │
│         cue_vy, obj_x, obj_y,        │
│         obj_vx, obj_vy]              │
│  (8维 float32 向量)                  │
└─────────────────┬───────────────────┘
                  │
         ▼
┌─────────────────────────────────────┐
│      Reward Computation              │
│  reward = -||cue_pos - obj_pos||    │
│  (鼓励将两球距离最小化)              │
└─────────────────┬───────────────────┘
                  │
         ▼
         return obs, reward, terminated, truncated, info
```

### 2.1 动作空间详情

| 属性 | 值 |
|------|-----|
| 维度 | 2 (dx, dy) |
| 范围 | [-1.0, 1.0] |
| 物理含义 | 冲量方向 (归一化) |
| 缩放后范围 | [0, 20] N*s |

### 2.2 观测空间详情

| 属性 | 值 |
|------|-----|
| 维度 | 8 |
| 数据类型 | float32 |
| 索引 0-3 | 母球 (x, y, vx, vy) |
| 索引 4-7 | 目标球 (x, y, vx, vy) |
| 物理范围 | ~[-2.5, 2.5] 米 |

### 2.3 奖励函数

$$r = -\sqrt{(x_{cue} - x_{obj})^2 + (y_{cue} - y_{obj})^2}$$

- 当两球重合时，奖励 = 0（最大）
- 当两球远离时，奖励为负（惩罚）

---

## 3. 数据采集预留点

### 3.1 日志接口

```python
class DataLogger(Protocol):
    def log_step(
        self,
        obs: BilliardsObservation,
        action: BilliardsAction,
        reward: float,
        next_obs: BilliardsObservation,
        done: bool,
    ) -> None: ...

    def log_episode(self, episode_data: EpisodeData) -> None: ...
```

### 3.2 采集开关

| 采集类型 | 配置键 | 说明 |
|----------|--------|------|
| 轨迹数据 | `collect_trajectories: bool` | 保存完整 episode |
| 奖励明细 | `collect_reward_details: bool` | 分解奖励各项 |
| 物理统计 | `collect_physics_stats: bool` | 碰撞次数、速度分布 |

### 3.3 输出格式

- 默认格式：**JSONL**（每行一条 record）
- 可选格式：**Parquet**（批量分析场景）
