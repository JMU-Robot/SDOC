[English](README.md) | **简体中文**

<h1 align="center"><em>State-Dependent Objective Coordination for End-to-End<br>Balance and Navigation</em></h1>
<h3 align="center"><em>Xuhao Huang<sup>1</sup>, Xitao Xu<sup>2</sup>, Yuxin Zheng<sup>1</sup>, Yunfan Ren<sup>3</sup>, Zheng Gong<sup>1,*</sup></em></h3>
<p align="center"><em>
<sup>1</sup> College of Computer Engineering, Jimei University<br>
<sup>2</sup> Tianfu Jiangxi Laboratory<br>
<sup>3</sup> Tongji University
</em></p>
<p align="center"><strong>IEEE Robotics and Automation Letters (RA-L) · 已接收</strong></p>
<p align="center"><a href="https://jmu-robot.github.io/SDOC/">项目主页</a> · <a href="https://arxiv.org/abs/2610.29142">论文预印本</a> · <a href="https://arxiv.org/pdf/2610.29142">PDF</a> · Isaac Sim 4.2.0 · Isaac Lab 1.2.0</p>

## 演示

<p align="center">
<img src="docs/images/demo-a.gif" width="23%" alt="BalanceBot 仿真与实物实验 (a)"> <img src="docs/images/demo-b.gif" width="23%" alt="BalanceBot 仿真与实物实验 (b)"> <img src="docs/images/demo-c.gif" width="23%" alt="BalanceBot 仿真与实物实验 (c)"> <img src="docs/images/demo-d.gif" width="23%" alt="BalanceBot 仿真与实物实验 (d)"><br>
<img src="docs/images/demo-e.gif" width="23%" alt="BalanceBot 仿真与实物实验 (e)"> <img src="docs/images/demo-f.gif" width="23%" alt="BalanceBot 仿真与实物实验 (f)"> <img src="docs/images/demo-g.gif" width="23%" alt="BalanceBot 仿真与实物实验 (g)"> <img src="docs/images/demo-h.gif" width="23%" alt="BalanceBot 仿真与实物实验 (h)">
</p>

匹配场景下的仿真与实物对比，以及陌生布局、动态障碍物和外部扰动下的实验。

### 仿真与实物对比 — SDOC_1

仿真与实物实验的并排对比（约 37 秒）。

[<img src="docs/demos/simulation.webp" alt="SDOC_1 预览：仿真与实物对比" width="704" height="396">](https://jmu-robot.github.io/SDOC/SDOC_1.mp4?v=5470d704789f)

[观看完整视频](https://jmu-robot.github.io/SDOC/SDOC_1.mp4?v=5470d704789f)

### 传感器安装、泛化与避障 — SDOC_2

开头介绍相机、LiDAR 的安装位置与感知覆盖范围，随后展示陌生环境、外部扰动和动态避障实验（约 68 秒）。

[<img src="docs/demos/generalization.webp" alt="SDOC_2 预览：传感器安装、泛化与避障" width="704" height="396">](https://jmu-robot.github.io/SDOC/SDOC_2.mp4?v=45769a5bde02)

[观看完整视频](https://jmu-robot.github.io/SDOC/SDOC_2.mp4?v=45769a5bde02)

## 研究概述

双轮平衡机器人的平衡控制、目标导航和障碍物避让共用轮端力矩输入。朝目标前进和保持直立可能产生冲突，而且目标间的权衡随姿态变化。

SDOC 根据俯仰角状态协调两个目标，训练统一的循环 PPO 策略。部署时，策略根据机载观测直接输出轮端力矩。

## 方法

![SDOC 训练与部署框架](docs/images/fig2.png)

**训练与部署框架**　状态依赖权重用于训练阶段的奖励构造，部署使用训练得到的 Actor。

俯仰角 θ 以弧度表示，权重定义为

$$
\beta(s)=\mathrm{clip}\left(\frac{|\theta|}{\pi/2},0,1\right)
$$

接近直立时提高导航目标的相对权重；姿态偏差增大时提高平衡目标的相对权重。平衡与导航奖励分别乘以 β(s) 和 1 − β(s)，安全相关惩罚单独加入。具体计算见 [env.py](Project/env.py)。

![基于俯仰角的目标协调](docs/images/fig3.png)

## 实验

| 场景 | 设置 |
|---|---|
| 仿真训练 | Isaac Sim 4.2.0，六种随机地图联合训练 |
| 仿真评估 | 每次选择一个地图，不同地图分别独立评估 |
| 实物实验 | BalanceBot 平衡、导航与避障 |
| Zero-shot Sim-to-Real | 仿真策略直接部署，并测试陌生布局、移动障碍物与外部扰动 |

实验协议和定量结果见[论文](https://arxiv.org/abs/2610.29142)。

## 安装

本项目已在以下 Linux 环境中进行训练和测试。

| 依赖 | 版本 |
|---|---|
| Python | 3.10 |
| NVIDIA Isaac Sim | 4.2.0 |
| NVIDIA Isaac Lab | 1.2.0 |
| PyTorch | 2.4.0+cu121 |
| NumPy | 1.26.4 |
| [RSL-RL](Project/rsl_rl/) | 2.0.1（本项目做了少量修改） |

### 环境安装

1. 激活 Python 3.10 环境，确保已安装对应版本的 Isaac Sim 和 PyTorch。以下命令均在项目根目录下执行。

2. 确认仓库中的 [balancebot.usd](Project/assets/balancebot.usd) 已完整下载，该模型随源码提供。

3. 在 Isaac Sim 4.2.0 环境中，执行以下命令安装本地扩展及相关依赖：

   ```bash
   ./isaaclab.sh -i
   ```

### 检查运行入口

执行以下命令可以在不启动 Isaac Sim 仿真的情况下检查训练和评估入口。

```bash
./isaaclab.sh -p Project/train.py --help
./isaaclab.sh -p Project/eval.py --help
```

## 训练

可以使用以下命令启动训练。

```bash
./isaaclab.sh -p Project/train.py --num_envs 256
```

上述命令启用仿真可视化窗口，使用 256 个并行仿真环境。

> **训练建议**：为保证实验结果的可复现性，建议训练时启用仿真可视化窗口，不添加 `--headless` 参数。

当前[地图配置](Project/map_importer.py)包含六列地形，每列至少需要分配一个机器人训练环境。

### 训练结果保存

**建议每次训练使用独立的工作目录。**

训练指标写入当前工作目录下的 `logs/train/`，包括 `actor_loss.txt`、`critic_loss.txt`、`mean_deg.txt`、`mean_reward.txt` 和 `success_rate.txt`。重新训练会清空这五个文件，并可能覆盖 `ppo_logs/` 中的同名模型。

## 评估

评估脚本根据训练成功率记录选择模型，恢复循环策略及归一化状态，并执行 10 个评估回合。

### 评估地图配置

评估时，将 `num_cols` 设置为 1，并在 `sub_terrains` 中保留一个启用的地形配置。在用于评估的 [map_importer.py](Project/map_importer.py) 副本中进行这些设置，并选择需要评估的地图难度。

建议在记录评估结果时，同时记录所使用的地图难度。地图布局会在每次启动时随机生成。

### 启动评估

在包含对应成功率日志和模型文件的工作目录中执行评估。

在项目根目录下执行：

```bash
./isaaclab.sh -p Project/eval.py
```

评估结果将写入：

```text
logs/eval/test_log.txt
```

每个回合都会重新创建 `logs/eval/` 下的机身俯仰角度和各轴角速度 TXT 文件。动作记录 `actions.csv` 仍保存在当前工作目录。

评估目录应包含同一次训练的记录与权重。不要把不同训练批次的文件混用。

```text
logs/train/success_rate.txt
ppo_logs/model_0.pt
ppo_logs/model_100.pt
...
```

## 仓库结构

```text
Project/
├── env.py
├── env_cfg.py
├── robot_importer.py
├── map_importer.py
├── terrain_generation.py
├── terrain_generator.py
├── train.py
├── eval.py
├── assets/balancebot.usd
└── rsl_rl/
source/
├── apps/
└── extensions/omni.isaac.lab/
docs/
├── images/
└── licenses/
isaaclab.sh
VERSION
README.md
README.zh-CN.md
```

## 论文引用

```bibtex
@misc{huang2026sdoc,
  title         = {State-Dependent Objective Coordination for End-to-End Balance and Navigation},
  author        = {Huang, Xuhao and Xu, Xitao and Zheng, Yuxin and Ren, Yunfan and Gong, Zheng},
  year          = {2026},
  eprint        = {2610.29142},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.29142}
}
```
