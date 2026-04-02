# AI-Billiards

> A 3D billiards reinforcement learning environment based on PyBullet and Gymnasium.

## 项目概述

AI-Billiards 是一个用于强化学习研究的 3D 台球物理模拟环境。目标是通过强化学习算法训练一个能够打台球的智能体。

## 技术栈

| 层级 | 技术 | 职责 |
|------|------|------|
| 物理引擎 | PyBullet | 刚体碰撞、台球运动模拟 |
| 环境接口 | Gymnasium | RL 标准接口 (reset/step/render) |
| 算法框架 | PyTorch | 策略网络、价值网络 |
| 编程语言 | Python | 主开发语言 |

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                     AI-Billiards                         │
├─────────────────────────────────────────────────────────┤
│                                                         │
│   ┌─────────────┐    ┌─────────────┐    ┌────────────┐ │
│   │  Algorithm  │───▶│   Interface │───▶│   Physics   │ │
│   │   (PyTorch) │    │  (Gymnasium)│    │  (PyBullet) │ │
│   └─────────────┘    └─────────────┘    └────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### 目录结构

```
ai-billiards/
├── main.py                      # 随机智能体验证循环
├── src/
│   ├── billiards_physics.py     # 物理层：PyBullet 物理模拟
│   └── envs/
│       └── billiards_env.py     # 接口层：Gymnasium 环境封装
└── docs/                        # 架构文档
```

## 当前进展

### Phase 1: 基础框架搭建 ✅

- [x] **物理层** (`src/billiards_physics.py`)
  - PyBullet 物理引擎集成
  - 台球桌、边界、球体建模
  - 碰撞检测与动量传递
  - `BilliardsPhysics` 类独立于 RL 框架

- [x] **接口层** (`src/envs/billiards_env.py`)
  - Gymnasium 标准接口实现
  - 观测空间：8维向量 (位置 + 速度)
  - 动作空间：2维冲量方向
  - 奖励函数：负欧氏距离

- [x] **验证循环** (`main.py`)
  - 随机智能体基线
  - 3 episodes × 5 steps 训练循环
  - 可视化验证

- [x] **文档**
  - `docs/ARCHITECTURE.md`: 架构设计
  - `docs/DATA_FLOW.md`: 数据流说明
  - `docs/ALGORITHMS.md`: 算法规范

## 使用方法

### 环境要求

```bash
pip install pybullet gymnasium numpy torch
```

### 运行验证

```bash
python main.py
```

### 创建自定义环境

```python
from src.envs.billiards_env import BilliardsEnv

env = BilliardsEnv(render_mode="human")
obs, info = env.reset()

action = env.action_space.sample()  # 或使用训练好的策略
obs, reward, terminated, truncated, info = env.step(action)

env.close()
```

## 未来规划

### Phase 2: 强化学习算法接入

- [ ] PPO (Proximal Policy Optimization) 策略梯度实现
- [ ] SAC (Soft Actor-Critic) 连续控制算法
- [ ] 神经网络架构设计 (Policy/Value Network)

### Phase 3: 完整环境特性

- [ ] 多个目标球
- [ ] 袋口检测与进球奖励
- [ ] 母球进袋惩罚
- [ ] 边界碰撞检测
- [ ] 图像观测模式（视觉输入）

### Phase 4: 训练与优化

- [ ] 超参数调优
- [ ] 训练可视化 (TensorBoard)
- [ ] 模型保存与加载
- [ ] 性能基准测试

## 物理参数

| 参数 | 值 | 说明 |
|------|------|------|
| 重力 | (0, 0, -9.81) m/s² | 标准地球重力 |
| 球体半径 | 0.028 m | 标准台球尺寸 |
| 球体质量 | 0.17 kg | 标准台球质量 |
| 恢复系数 | 0.9 | 球体弹性 |
| 摩擦系数 | 0.05 | 滚动摩擦 |
| 停止阈值 | 0.005 m/s | 速度阈值 |

## 许可证

本项目仅用于科研和教育目的。
