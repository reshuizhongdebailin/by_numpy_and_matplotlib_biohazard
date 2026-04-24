# Biohazard Simulation

一个基于 `matplotlib` 动画的二维生化传播仿真：
- 蓝点表示人类（Human）
- 红点表示感染者（Zombie）
- 左图是空间中的移动与感染过程
- 右图是人类/感染者数量随时间变化曲线

仿真采用**周期边界**（torus，环面空间）：个体越过边界会从另一侧出现。

## 1. 模型机制

每个时间步（step）包含两个阶段：

1. 运动阶段
- `basic` 模式：人类和感染者都做随机游走
- `upgrade` 模式：人类朝最近感染者反方向逃跑，感染者朝最近人类方向追逐

2. 感染阶段
- 若人类与任一感染者的最短环面距离小于感染半径 `infection_radius`，则该人类变为感染者

距离计算使用环面最短位移向量（见 `torus_delta`）。

## 2. 代码结构说明

主文件：`biohazard_sim.py`

- `SimConfig`：仿真参数数据类
- `wrap_position(x, L)`：将位置映射到 `[0, L)`，实现周期边界
- `torus_delta(from_pos, to_pos, L)`：在周期边界下计算最短位移
- `BiohazardSim`
  - `__init__`：初始化人群、随机选取 Patient Zero
  - `_move_basic`：基础随机运动
  - `_move_upgrade`：追逃策略运动
  - `_infection_phase`：感染判定与状态转移
  - `step`：执行一个时间步并记录历史数据
  - `is_done`：结束条件（无人类或达到最大步数）
- `run_animation(cfg)`：创建左右双图并驱动动画刷新
- `parse_args()`：解析命令行参数并构造配置

## 3. 环境与安装

建议 Python 3.9+。

安装依赖：

```bash
pip install matplotlib numpy
```

## 4. 运行方式

在项目目录执行：

```bash
python biohazard_sim.py
```

使用可选参数：

```bash
python biohazard_sim.py --mode upgrade --n 200 --size 120 --radius 3.0 --max-steps 600 --seed 7
```

## 5. 参数说明

- `--mode`：`basic` 或 `upgrade`（默认 `upgrade`）
- `--n`：初始总人数（包含 1 个初始感染者）
- `--size`：世界边长 `L`
- `--radius`：感染半径
- `--max-steps`：最大仿真步数
- `--seed`：随机种子（用于复现实验）

## 6. 可视化输出解读

- 左图：
  - 蓝点数量减少、红点数量增加表示传播进行中
  - 周期边界下，个体可能从另一侧“穿出”
- 右图：
  - Alive 曲线下降，Zombie 曲线上升
  - 终局常见为：Alive 降至 0

## 7. 可扩展方向

可在当前架构上继续加入：
- 感染概率（非 100% 转化）
- 潜伏期/恢复机制（SIR/SEIR 风格）
- 障碍物与非均匀地形
- 多种个体策略（群体协作、避障、噪声感知）
- 多次重复试验并统计平均曲线

## 8. 备注

当前 `upgrade` 模式下，默认感染者速度（3.0）高于人类速度（2.0），因此通常传播更快、灭绝更彻底。
