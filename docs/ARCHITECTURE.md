# 架构设计与思想白皮书

> 本文档描述 AI-Billiards 的整体架构设计、模块职责划分以及关键设计决策。

---

## 1. 整体架构图意向

```
┌─────────────────────────────────────────────────────────┐
│                     AI-Billiards                         │
├─────────────────────────────────────────────────────────┤
│                                                         │
│   ┌─────────────┐    ┌─────────────┐    ┌────────────┐ │
│   │  Algorithm  │───▶│   Interface │───▶│   Physics   │ │
│   │   (PyTorch) │    │  (Gymnasium)│    │  (PyBullet) │ │
│   └─────────────┘    └─────────────┘    └────────────┘ │
│          │                  │                   │       │
│          └──────────────────┴───────────────────┘       │
│                            │                             │
│                     ┌────────────┐                      │
│                     │    Data    │                       │
│                     │  (Buffer)  │                       │
│                     └────────────┘                      │
└─────────────────────────────────────────────────────────┘
```

### 层级依赖关系（由内向外）

1. **Physics Layer** → 无外部依赖
2. **Interface Layer** → 依赖 Physics Layer
3. **Algorithm Layer** → 依赖 Interface Layer
4. **Data Layer** → 依赖 Interface Layer

---

## 2. 模块职责划分

### 2.1 物理层 (src/billiards_physics.py)

| 模块 | 职责 | 关键类/函数 |
|------|------|------------|
| `billiards_physics.py` | 台球桌物理模拟、碰撞检测 | `BilliardsPhysics` |

#### BilliardsPhysics 类详解

`BilliardsPhysics` 是物理层的核心类，提供独立的 PyBullet 物理模拟，不依赖 Gymnasium。

**设计原则**：
- 严格解耦：物理层独立运行，与 RL 接口层分离
- 确定性模拟：通过固定参数和 CCD 防止穿模
- 完整场景：包含桌面、边界 Cushion、球体

**关键物理参数**：

| 参数 | 值 | 说明 |
|------|------|------|
| 重力 | (0, 0, -9.81) m/s² | 标准地球重力 |
| 恢复系数 | 0.9 | 球体弹性 |
| 摩擦系数 | 0.05 | 滚动摩擦（台球毛毡） |
| 球体半径 | 0.028 m | 标准台球尺寸 |
| 球体质量 | 0.17 kg | 标准台球质量 |
| CCD 阈值 | 自动启用 | 防止高速穿模 |

**核心方法**：

| 方法 | 签名 | 职责 |
|------|------|------|
| `reset()` | `() -> None` | 重置球位置和速度 |
| `apply_impulse()` | `(impulse_x, impulse_y) -> None` | 对 Cue Ball 施加冲量 |
| `step_until_stopped()` | `() -> Tuple[Tuple[float, float], Tuple[float, float]]` | 模拟至静止，返回最终位置 |
| `get_state()` | `() -> Dict[str, Dict]` | 获取所有球的完整状态 |

**状态返回格式**：

```python
{
    'cue_ball': {
        'position': np.array([x, y, z]),
        'velocity': np.array([vx, vy, vz]),
        'orientation': np.array([x, y, z, w]),
        'angular_velocity': np.array([wx, wy, wz])
    },
    'object_ball': { ... }
}
```

### 2.2 接口层 (src/envs/)

| 模块 | 职责 | 关键类/函数 |
|------|------|------------|
| `billiards_env.py` | Gymnasium Env 实现 | `BilliardsEnv` |
| `reward.py` | 奖励函数定义 | `compute_reward()` |
| `observation.py` | 状态空间构造 | `get_observation()` |
| `action.py` | 动作空间定义 | `BilliardsActionSpace` |

#### BilliardsEnv 类详解

`BilliardsEnv` 是接口层的核心类，封装 `BilliardsPhysics` 并暴露标准 Gymnasium 接口。

**设计原则**：
- 严格封装：环境内部管理物理引擎，外部只看到 observation/action/reward
- 向量观测：使用 8D 特征向量而非图像（高效，便于 RL 算法）

**观测空间 (Box 8维)**：

| 索引 | 含义 | 单位 |
|------|------|------|
| 0-1 | 母球位置 (x, y) | 米 |
| 2-3 | 母球速度 (vx, vy) | m/s |
| 4-5 | 目标球位置 (x, y) | 米 |
| 6-7 | 目标球速度 (vx, vy) | m/s |

**动作空间 (Box 2维)**：

| 范围 | 物理含义 |
|------|----------|
| [-1, 1]² | 归一化冲量方向 |
| 缩放后 | [0, 20] N*s |

**奖励函数**：

$$r = -\sqrt{(x_{cue} - x_{obj})^2 + (y_{cue} - y_{obj})^2}$$

鼓励 Agent 将两球距离最小化（碰撞目标球）。

### 2.3 算法层 (src/algos/) *(预留)*

| 模块 | 职责 | 关键类/函数 |
|------|------|------------|
| `ppo.py` | PPO 算法实现 | `PPOAgent` |
| `sac.py` | SAC 算法实现 | `SACAgent` |
| `network.py` | 神经网络架构 | `PolicyNetwork`, `ValueNetwork` |

### 2.4 数据层 *(预留)*

| 模块 | 职责 | 关键类/函数 |
|------|------|------------|
| `replay_buffer.py` | 轨迹回放缓存 | `ReplayBuffer` |
| `trajectory.py` | 轨迹采样与存储 | `TrajectoryCollector` |

---

## 3. 设计模式与权衡

### 3.1 组合优于继承

所有物理组件（桌、球、杆）通过组合方式构建，而非单继承树。

**理由**：台球物理组件之间无明显"是-一个"关系，组合更灵活。

### 3.2 物理步长与 RL 步长分离

```
物理步长 (PyBullet): 1/240 s (高精度)
RL 步长 (step()):    1/60 s   (可配置)
```

### 3.3 确定性保证

- 固定随机种子传播路径
- 物理引擎使用确定性模式（如果支持）
- 动作空间离散化避免浮点精度争议

### 3.4 关键权衡记录

| 权衡项 | 决策 | 理由 |
|--------|------|------|
| 物理引擎选择 | PyBullet 而非 PhysX/Box2D | 开源、Python 原生、确定性支持 |
| 环境框架选择 | Gymnasium 而非 Stable-Baselines3 | 社区标准、文档完善 |
| 状态表示 | 图像 vs 特征向量 | 初期使用特征向量（高效）；预留图像分支 |
| 多球支持 | 单球优先 | 简化问题，逐步复杂化 |
