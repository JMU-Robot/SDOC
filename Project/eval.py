"""Select and evaluate an SDOC checkpoint in a single environment."""

import csv
import os
from pathlib import Path

import numpy as np
import torch
from train import TRAIN_LOG_DIR, launch_simulation, make_runner_cfg


EVAL_LOG_DIR = Path("logs/eval")


def pick_best_step_from_success_rate(
    success_rate_file: str = str(TRAIN_LOG_DIR / "success_rate.txt"),
    step_divisor: int = 100,
    start_step_index: int = 0,
    eps_abs: float = 0.03,  # near-best 区间
    lookahead_steps: int = 90,  # 后面看90个step
    collapse_threshold: float | None = None,
    # 如果 collapse_threshold=None，则使用 thr = r_max - eps_abs
    require_full_lookahead: bool = True,  # 末尾没有足够未来数据时是否拒绝
    debug: bool = True,
):
    """
    规则：
      1) 只考虑 step%step_divisor==0 的点作为候选
      2) 计算 r_max（在候选集合内）
      3) near-best: rate >= r_max - eps_abs
      4) 对每个 near-best 候选（从新到旧）：
           取其后 lookahead_steps 个step的 success_rate 最小值 future_min
           若 future_min < collapse_thr 则踢掉
         其中 collapse_thr = collapse_threshold (若给定) 否则 r_max - eps_abs
      5) 返回第一个通过者；否则回退到 near-best 中 rate 最大并列取靠后
    """
    if not os.path.exists(success_rate_file):
        raise FileNotFoundError(f"[ERROR] success_rate file not found: {success_rate_file}")

    # 读全量 success_rate：index->rate
    rates = []
    with open(success_rate_file, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            s = line.strip()
            if not s:
                rates.append(None)
                continue
            try:
                rates.append(float(s))
            except ValueError:
                rates.append(None)

    # 构造候选记录 (line_idx, step, rate)
    records = []
    for line_idx, r in enumerate(rates):
        if r is None:
            continue
        step = line_idx + start_step_index
        if step % step_divisor != 0:
            continue
        records.append((line_idx, step, r))

    if not records:
        raise RuntimeError(f"[ERROR] 没有任何满足 step%{step_divisor}==0 的 success_rate 记录")

    r_max = max(r for _, _, r in records)
    thr = r_max - eps_abs

    collapse_thr = thr if collapse_threshold is None else collapse_threshold

    near = [(li, st, r) for (li, st, r) in records if r >= thr]
    near.sort(key=lambda x: x[1], reverse=True)  # step 从大到小（偏好更新）

    if debug:
        print("\n[DEBUG] ===== pick_best_step (A + lookahead-min filter) =====")
        print(f"[DEBUG] total candidates (step%{step_divisor}==0) = {len(records)}")
        print(f"[DEBUG] r_max={r_max}")
        print(f"[DEBUG] near-best thr = r_max - {eps_abs} = {thr}")
        print(f"[DEBUG] collapse_thr = {collapse_thr}")
        print(f"[DEBUG] lookahead_steps = {lookahead_steps}")
        print(f"[DEBUG] near-best count = {len(near)}")
        print(f"[DEBUG] require_full_lookahead = {require_full_lookahead}")

    def future_min_from_line(line_idx: int) -> float | None:
        # 后面 lookahead_steps 个 step：line_idx+1 ... line_idx+lookahead_steps
        start = line_idx + 1
        end = line_idx + lookahead_steps
        if end >= len(rates):
            if require_full_lookahead:
                return None
            end = len(rates) - 1

        window = [rates[i] for i in range(start, end + 1) if rates[i] is not None]
        if not window:
            return None
        return min(window)

    # 逐个候选检查“未来最小值”
    for li, st, r in near:
        fmin = future_min_from_line(li)
        if fmin is None:
            if debug:
                print(f"[DEBUG] reject step={st}, rate={r} (insufficient/empty future window)")
            continue

        if fmin < collapse_thr:
            if debug:
                print(f"[DEBUG] reject step={st}, rate={r} (future_min={fmin} < collapse_thr={collapse_thr})")
            continue

        if debug:
            print(f"[DEBUG] accept step={st}, rate={r} (future_min={fmin} >= collapse_thr={collapse_thr})")
        return st, r

    # 如果全部被踢掉：回退到 near-best 中 rate 最大并列取靠后
    best_li, best_st, best_r = max(near, key=lambda x: (x[2], x[1], x[0]))
    if debug:
        print(f"[DEBUG] fallback accept step={best_st}, rate={best_r}")
    return best_st, best_r


def resolve_model_path_from_step(
    step: int,
    log_dir: str = "./ppo_logs",
    model_prefix: str = "model_",
    model_suffix: str = ".pt",
    debug: bool = True,
):
    model_path = os.path.join(log_dir, f"{model_prefix}{step}{model_suffix}")
    if debug:
        print(f"[DEBUG] resolved model_path: {model_path}")

    if not os.path.exists(model_path):
        # 额外输出：列出附近的一些模型，方便你立刻看命名是否一致
        nearby = []
        try:
            for name in os.listdir(log_dir):
                if name.startswith(model_prefix) and name.endswith(model_suffix):
                    # 提取数字
                    num = None
                    try:
                        num = int(name[len(model_prefix) : -len(model_suffix)])
                    except Exception:
                        continue
                    if abs(num - step) <= 500:  # 附近500步
                        nearby.append(num)
            nearby.sort()
        except Exception:
            pass

        raise FileNotFoundError(
            f"[ERROR] 找不到模型文件：{model_path}\n"
            f"可能原因：\n"
            f"1) 模型命名不叫 model_{step}.pt；\n"
            f"2) 你的保存 step 不等于 success_rate 的 step；\n"
            f"3) log_dir 不对。\n"
            f"附近存在的 step: {nearby[:50]}{'...' if len(nearby) > 50 else ''}"
        )

    return model_path


def evaluate_model(model_path, num_episodes=100, noise_scale=0.0):
    from env import BalanceNaviEnv
    from env_cfg import make_env_cfg
    from rsl_rl.runners import OnPolicyRunner
    from terrain_generator import configure_goal

    eval_env = BalanceNaviEnv(cfg=make_env_cfg(1), noise_scale=noise_scale)
    train_cfg = make_runner_cfg(num_steps_per_env=32, save_interval=500)
    eval_runner = OnPolicyRunner(env=eval_env, train_cfg=train_cfg, log_dir=None, device=eval_env.device)

    configure_goal(eval_env)
    # 3. 加载模型
    eval_runner.load(model_path)
    print("load model:", model_path)
    if noise_scale:
        print("add noise")
    else:
        print("no noise")
    policy = eval_runner.get_inference_policy()

    episode_lengths = []
    success_lengths = []
    success_count = 0
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_LOG_DIR / "test_log.txt").unlink(missing_ok=True)

    for ep in range(num_episodes):
        for file in [
            "state_main.csv",
            "lidar.csv",
            "state_extra.csv",
            "actions.csv",
            EVAL_LOG_DIR / "test_deg.txt",
            EVAL_LOG_DIR / "test_yaw_vel.txt",
            EVAL_LOG_DIR / "test_pitch_vel.txt",
        ]:
            if os.path.exists(file):
                os.remove(file)
                print("delete", file)

        obs = eval_env.reset()
        done = False
        steps = 0

        if hasattr(eval_runner.alg.actor_critic, "reset_hidden_states"):
            eval_runner.alg.actor_critic.reset_hidden_states()

        # 存储每 step 的数据
        action_rows = []

        # 每个 episode 单独统计 mean_deg
        ep_deg = []

        # action 统计：保存每一步的 action_np

        while not done:
            with torch.no_grad():
                actions = policy(obs)
                action_np = actions.squeeze(0).cpu().numpy()

            action_rows.append(list(action_np))

            obs, reward_components, done, _, info = eval_env.step(actions)

            with (EVAL_LOG_DIR / "test_deg.txt").open("a") as f:
                f.write(f"{eval_env.mean_abs_deg}\n")
            with (EVAL_LOG_DIR / "test_yaw_vel.txt").open("a") as f:
                f.write(f"{eval_env.yaw_rate.item()}\n")
            with (EVAL_LOG_DIR / "test_pitch_vel.txt").open("a") as f:
                f.write(f"{eval_env.pitch_rate.item()}\n")

            ep_deg.append(eval_env.mean_abs_deg)

            steps += 1

        with open("actions.csv", "a", newline="") as f:
            csv.writer(f).writerows(action_rows)

        # action 统计输出（均值 + 最大值 + 每维统计）
        action_arr = np.asarray(action_rows, dtype=np.float32)  # [T, action_dim]
        action_mean = float(action_arr.mean()) if action_arr.size else 0.0
        action_abs_mean = float(np.abs(action_arr).mean()) if action_arr.size else 0.0
        action_abs_max = float(np.abs(action_arr).max()) if action_arr.size else 0.0

        per_dim_mean = action_arr.mean(axis=0) if action_arr.size else np.array([])
        per_dim_abs_max = np.abs(action_arr).max(axis=0) if action_arr.size else np.array([])

        print(f"[ACTION STATS] mean={action_mean:.6f}, abs_mean={action_abs_mean:.6f}, abs_max={action_abs_max:.6f}")
        print(f"[ACTION STATS PER DIM] mean={per_dim_mean.tolist()}, abs_max={per_dim_abs_max.tolist()}")

        with (EVAL_LOG_DIR / "test_log.txt").open("a") as file:
            file.write(
                f"[ACTION STATS] mean={action_mean:.6f}, abs_mean={action_abs_mean:.6f}, abs_max={action_abs_max:.6f}\n"
            )
            file.write(f"[ACTION STATS PER DIM] mean={per_dim_mean.tolist()}, abs_max={per_dim_abs_max.tolist()}\n")

        # 记录统计
        episode_lengths.append(steps)
        mean_deg = np.mean(ep_deg) if ep_deg else 0.0

        if info == "Reach goal":
            success_lengths.append(steps)
            success_count += 1

        cur_sr = success_count / (ep + 1) * 100
        print(
            f"Episode: {ep + 1}, Length: {steps}, Done by: {info}, Mean Deg: {mean_deg}, Current success rate:{cur_sr}%"
        )
        with (EVAL_LOG_DIR / "test_log.txt").open("a") as file:
            file.write(
                f"Episode: {ep + 1}, Length: {steps}, Done by: {info}, Mean Deg: {mean_deg}, Current success rate:{cur_sr}%\n\n"
            )

    avg_episode_length = np.mean(episode_lengths)
    avg_success_length = np.mean(success_lengths) if success_lengths else 0
    success_rate = success_count / num_episodes
    print(f"\nEvaluation Complete ({num_episodes} episodes)")
    print(
        f"Success Rate: {success_rate:.2f}, Average Episode Length: {avg_episode_length:.2f}, Average Success Length: {avg_success_length:.2f}"
    )
    with (EVAL_LOG_DIR / "test_log.txt").open("a") as file:
        file.write("=================================================================\n")
        file.write(
            f"Evaluation Complete {num_episodes} episodes, Success Rate: {success_rate:.2f}, Average Episode Length: {avg_episode_length:.2f}, Average Success Length: {avg_success_length:.2f}\n"
        )
        file.write("=================================================================\n")

    return episode_lengths


def evaluate():
    selected_iteration, best_rate = pick_best_step_from_success_rate(
        step_divisor=100,
        start_step_index=0,
        eps_abs=0.015,
        lookahead_steps=90,
        collapse_threshold=None,  # 用 thr = r_max - eps_abs 作为崩盘阈值
        require_full_lookahead=True,  # 末尾没90步未来数据就拒绝（更稳）
        debug=True,
    )
    print(f"[DEBUG] selected step={selected_iteration}, rate={best_rate}")

    model_path = resolve_model_path_from_step(selected_iteration)
    evaluate_model(model_path, num_episodes=10, noise_scale=0.02)


if __name__ == "__main__":
    launcher, args = launch_simulation(evaluation=True)
    try:
        evaluate()
    finally:
        launcher.app.close()
