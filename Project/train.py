"""Train the SDOC policy using the project-local RSL-RL package."""

import argparse
from pathlib import Path


TRAIN_LOG_DIR = Path("logs/train")


def launch_simulation(*, evaluation=False):
    parser = argparse.ArgumentParser(description="SDOC balance and navigation")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--num_envs", type=int, default=1)
    # Retain the original CLI flags for existing launch commands.
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--geom_sphere", action="store_true")
    args = parser.parse_args()
    if evaluation:
        if args.num_envs != 1:
            parser.error("Evaluation requires --num_envs 1.")
    else:
        batches = make_runner_cfg(24, 100)["algorithm"]["num_mini_batches"]
        if args.num_envs < batches:
            parser.error(f"Recurrent PPO requires at least {batches} environments. Set --num_envs {batches} or more.")
    from omni.isaac.lab.app import AppLauncher

    launcher = AppLauncher(headless=args.headless, enable_cameras=True)
    from omni.isaac.core.utils.extensions import enable_extension

    enable_extension("omni.kit.primitive.mesh")
    return launcher, args


def make_runner_cfg(num_steps_per_env, save_interval):
    """Return fresh dictionaries because the runner consumes the class names."""
    return {
        "num_steps_per_env": num_steps_per_env,  # 每个环境每次迭代的步数
        "save_interval": save_interval,  # 保存间隔
        "empirical_normalization": True,  # 启用经验归一化
        # 算法配置（PPO）
        "algorithm": {
            "class_name": "PPO",
            "learning_rate": 1e-4,
            "gamma": 0.995,
            "clip_param": 0.1,
            "entropy_coef": 0.02,
            "num_learning_epochs": 4,
            "num_mini_batches": 5,
            "max_grad_norm": 1.0,
            "use_clipped_value_loss": True,
            "schedule": "adaptive",  # 学习率调度策略
        },
        # 策略网络配置
        "policy": {
            "class_name": "ActorCriticRecurrent",
            "activation": "tanh",
            "actor_hidden_dims": [128, 64],
            "critic_hidden_dims": [128, 64],
            "rnn_type": "lstm",
            "rnn_hidden_size": 256,
            "rnn_num_layers": 1,
            "init_noise_std": 1.0,
        },
    }


def train(num_envs):
    from env import BalanceNaviEnv
    from env_cfg import make_env_cfg
    from rsl_rl.runners import OnPolicyRunner
    from terrain_generator import configure_goal

    TRAIN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("actor_loss.txt", "critic_loss.txt", "success_rate.txt", "mean_reward.txt", "mean_deg.txt"):
        (TRAIN_LOG_DIR / name).unlink(missing_ok=True)

    env = BalanceNaviEnv(cfg=make_env_cfg(num_envs), noise_scale=0.02)
    env.reset()

    train_cfg = make_runner_cfg(num_steps_per_env=24, save_interval=100)
    train_cfg["metrics_dir"] = TRAIN_LOG_DIR
    log_dir = "./ppo_logs"  # 新的日志目录

    runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=log_dir, device=env.device)

    configure_goal(env)
    runner.learn(1000000, True)


if __name__ == "__main__":
    launcher, args = launch_simulation()
    try:
        train(args.num_envs)
    finally:
        launcher.app.close()
