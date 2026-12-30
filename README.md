**English** | [简体中文](README.zh-CN.md)

<h1 align="center"><em>State-Dependent Objective Coordination for End-to-End<br>Balance and Navigation</em></h1>
<h3 align="center"><em>Xuhao Huang<sup>1</sup>, Xitao Xu<sup>2</sup>, Yuxin Zheng<sup>1</sup>, Yunfan Ren<sup>3</sup>, Zheng Gong<sup>1,*</sup></em></h3>
<p align="center"><em>
<sup>1</sup> College of Computer Engineering, Jimei University<br>
<sup>2</sup> Tianfu Jiangxi Laboratory<br>
<sup>3</sup> Tongji University
</em></p>
<p align="center"><strong>IEEE Robotics and Automation Letters (RA-L) · Accepted</strong></p>
<p align="center"><a href="https://jmu-robot.github.io/SDOC/">Project Website</a> · <a href="https://arxiv.org/abs/2610.29142">Paper</a> · <a href="https://arxiv.org/pdf/2610.29142">PDF</a> · Isaac Sim 4.2.0 · Isaac Lab 1.2.0</p>

## Demonstration

<p align="center">
<img src="docs/images/demo-a.gif" width="23%" alt="BalanceBot simulation and hardware experiments (a)"> <img src="docs/images/demo-b.gif" width="23%" alt="BalanceBot simulation and hardware experiments (b)"> <img src="docs/images/demo-c.gif" width="23%" alt="BalanceBot simulation and hardware experiments (c)"> <img src="docs/images/demo-d.gif" width="23%" alt="BalanceBot simulation and hardware experiments (d)"><br>
<img src="docs/images/demo-e.gif" width="23%" alt="BalanceBot simulation and hardware experiments (e)"> <img src="docs/images/demo-f.gif" width="23%" alt="BalanceBot simulation and hardware experiments (f)"> <img src="docs/images/demo-g.gif" width="23%" alt="BalanceBot simulation and hardware experiments (g)"> <img src="docs/images/demo-h.gif" width="23%" alt="BalanceBot simulation and hardware experiments (h)">
</p>

Simulation and hardware comparisons in matched layouts, followed by trials with unseen layouts, moving obstacles and external disturbances.

### Simulation and hardware — SDOC_1

Side-by-side simulation and hardware experiments (37 seconds).

[<img src="docs/demos/simulation.webp" alt="Preview of SDOC_1: simulation and hardware experiments" width="704" height="396">](https://jmu-robot.github.io/SDOC/SDOC_1.mp4?v=5470d704789f)

[Watch the full video](https://jmu-robot.github.io/SDOC/SDOC_1.mp4?v=5470d704789f)

### Sensor setup, generalization and obstacle avoidance — SDOC_2

Starts with the camera and LiDAR mounting positions and sensing coverage, followed by unseen environments, external disturbances and dynamic obstacle avoidance (68 seconds).

[<img src="docs/demos/generalization.webp" alt="Preview of SDOC_2: sensor setup, generalization and obstacle avoidance" width="704" height="396">](https://jmu-robot.github.io/SDOC/SDOC_2.mp4?v=45769a5bde02)

[Watch the full video](https://jmu-robot.github.io/SDOC/SDOC_2.mp4?v=45769a5bde02)

## Overview

Balance stabilization, goal-directed navigation and obstacle avoidance share the wheel-torque inputs of a two-wheeled balancing robot. Moving toward the goal can conflict with staying upright, and the trade-off changes with attitude.

SDOC coordinates the two objectives using pitch state to train a unified recurrent PPO policy. At deployment, the policy maps onboard observations directly to wheel torques.

## Method

![SDOC training and deployment framework](docs/images/fig2.png)

**Training and deployment framework.** State-dependent weighting constructs the training reward. Deployment uses the trained actor.

For pitch angle θ in radians, the weight is

$$
\beta(s)=\mathrm{clip}\left(\frac{|\theta|}{\pi/2},0,1\right)
$$

Near upright, navigation receives greater relative weight. As attitude deviation grows, balance receives more weight. The balance and navigation rewards are weighted by β(s) and 1 − β(s), with safety-related penalties added separately. See [env.py](Project/env.py) for the implementation.

![Pitch-based objective coordination](docs/images/fig3.png)

## Experiments

| Setting | Protocol |
|---|---|
| Simulation training | Isaac Sim 4.2.0 with joint training across six randomized maps |
| Simulation evaluation | One map per evaluation run, evaluated separately across maps |
| Hardware | BalanceBot balance, navigation and obstacle avoidance |
| Zero-shot sim-to-real | Direct deployment of the simulated policy, tested with unseen layouts, moving obstacles and external disturbances |

See the [paper](https://arxiv.org/abs/2610.29142) for protocols and quantitative results.

## Installation

We trained and tested SDOC on Linux with the following versions.

| Dependency | Version |
|---|---|
| Python | 3.10 |
| NVIDIA Isaac Sim | 4.2.0 |
| NVIDIA Isaac Lab | 1.2.0 |
| PyTorch | 2.4.0+cu121 |
| NumPy | 1.26.4 |
| [RSL-RL](Project/rsl_rl/) | 2.0.1 with minor modifications |

### Setup

1. Activate a Python 3.10 environment with the Isaac Sim and PyTorch versions listed above. Run the commands below from the repository root.

2. Verify that the bundled [balancebot.usd](Project/assets/balancebot.usd) model has downloaded completely.

3. Install the local extension and supporting packages in the Isaac Sim 4.2.0 environment.

   ```bash
   ./isaaclab.sh -i
   ```

### Check the entry points

Check the training and evaluation commands without starting the simulator.

```bash
./isaaclab.sh -p Project/train.py --help
./isaaclab.sh -p Project/eval.py --help
```

## Training

You can start training with the following command.

```bash
./isaaclab.sh -p Project/train.py --num_envs 256
```

This command enables the simulator window and uses 256 parallel simulation environments.

> **Training recommendation** — To reproduce our experimental setup, keep the simulator window enabled and omit `--headless` during training.

The current [map configuration](Project/map_importer.py) has six terrain columns. Each column requires at least one training environment.

### Training outputs

**Use a separate working directory for each run.**

Training writes five files to `logs/train/` under the current working directory: `actor_loss.txt`, `critic_loss.txt`, `mean_deg.txt`, `mean_reward.txt` and `success_rate.txt`. Starting a new run clears these files and may overwrite checkpoints with matching names in `ppo_logs/`.

## Evaluation

The evaluator selects a checkpoint based on the training success-rate records, restores the recurrent policy and normalization state, and runs 10 evaluation episodes.

### Configure the evaluation map

For evaluation, configure a single map by setting `num_cols=1` and keeping one active entry in `sub_terrains`. Make these changes in an evaluation copy of [map_importer.py](Project/map_importer.py) and select the difficulty you want to evaluate.

Record the selected difficulty with your results. The simulator generates a random map layout at startup.

### Run evaluation

Run the evaluator from the working directory containing the matching success log and checkpoints. From the repository root, run:

```bash
./isaaclab.sh -p Project/eval.py
```

The evaluator writes episode results to:

```text
logs/eval/test_log.txt
```

Each episode recreates the body pitch angle and per-axis angular velocity TXT files in `logs/eval/`. The action log `actions.csv` stays in the current working directory.

Evaluation requires records and checkpoints from the same training run. Keep files from different runs separate.

```text
logs/train/success_rate.txt
ppo_logs/model_0.pt
ppo_logs/model_100.pt
...
```

## Repository structure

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

## Citation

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
