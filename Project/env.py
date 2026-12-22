# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import builtins
from collections import deque
from typing import Any

import numpy as np
import omni.isaac.core.utils.torch as torch_utils
import omni.log
import torch
from omni.isaac.lab.envs.manager_based_env_cfg import ManagerBasedEnvCfg
from omni.isaac.lab.envs.ui import ViewportCameraController
from omni.isaac.lab.managers import ActionManager, EventManager, ObservationManager
from omni.isaac.lab.scene import InteractiveScene
from omni.isaac.lab.sim import SimulationContext
from omni.isaac.lab.utils.math import matrix_from_quat
from omni.isaac.lab.utils.timer import Timer


class BalanceNaviEnv:
    """SDOC simulation and observation/reward protocol for the local PPO runner."""

    def __init__(self, cfg: ManagerBasedEnvCfg, noise_scale=0.0):
        if hasattr(cfg, "validate"):
            cfg.validate()
        self.cfg = cfg
        self._is_closed = False
        if self.cfg.seed is not None:
            self.cfg.seed = self.seed(self.cfg.seed)
        else:
            omni.log.warn("Seed not set for the environment. The environment creation may not be deterministic.")
        if SimulationContext.instance() is None:
            self.sim: SimulationContext = SimulationContext(self.cfg.sim)
        else:
            if not builtins.ISAAC_LAUNCHED_FROM_TERMINAL:
                raise RuntimeError("Simulation context already exists. Cannot create a new one.")
            self.sim: SimulationContext = SimulationContext.instance()
        if self.cfg.sim.render_interval < self.cfg.decimation:
            msg = (
                f"The render interval ({self.cfg.sim.render_interval}) is smaller than the decimation "
                f"({self.cfg.decimation}). Multiple render calls will happen for each environment step. "
                "If this is not intended, set the render interval to be equal to the decimation."
            )
            omni.log.warn(msg)
        self._sim_step_counter = 0
        with Timer("[INFO]: Time taken for scene creation", "scene_creation"):
            self.scene = InteractiveScene(self.cfg.scene)
        if self.sim.render_mode >= self.sim.RenderMode.PARTIAL_RENDERING:
            self.viewport_camera_controller = ViewportCameraController(self, self.cfg.viewer)
        else:
            self.viewport_camera_controller = None
        if builtins.ISAAC_LAUNCHED_FROM_TERMINAL is False:
            with Timer("[INFO]: Time taken for simulation start", "simulation_start"):
                self.sim.reset()
            self.load_managers()
        if "cuda" in self.device:
            torch.cuda.set_device(self.device)
        if self.sim.has_gui() and self.cfg.ui_window_class_type is not None:
            self._window = self.cfg.ui_window_class_type(self, window_name="IsaacLab")
        else:
            self._window = None
        self.num_actions = 2
        self.obs_dims = 27
        self.extras = dict()

        self.reset_buf = torch.ones((self.scene.num_envs,), device=self.device)
        self.actor_obs = torch.zeros((self.scene.num_envs, self.obs_dims), device=self.device)
        self.critic_obs = torch.zeros((self.scene.num_envs, self.obs_dims + 1), device=self.device)
        self.episode_length_buf = torch.zeros((self.scene.num_envs,), device=self.device)

        self.collision_forces = torch.zeros((self.scene.num_envs,), device=self.device)
        self.contact_steps = torch.zeros((self.scene.num_envs,), device=self.device)
        self.initial_pos_env = torch.zeros((self.num_envs, 3), device=self.device)
        self.prev_pos_env = torch.zeros((self.num_envs, 3), device=self.device)
        self.prev_distances = torch.zeros((self.num_envs,), device=self.device)

        # Balance obs
        self.pitch_rad = torch.zeros((self.num_envs,), device=self.device)
        self.normalized_pitch = torch.zeros((self.num_envs,), device=self.device)
        self.pitch_rate = torch.zeros((self.num_envs,), device=self.device)
        self.yaw_rate = torch.zeros((self.num_envs,), device=self.device)
        self.left_wheel_rate = torch.zeros((self.num_envs,), device=self.device)
        self.right_wheel_rate = torch.zeros((self.num_envs,), device=self.device)

        # Navigation obs
        self.lidar_distance = torch.ones((self.num_envs, 20), device=self.device) * 2.0
        self.heading_cosine = torch.zeros((self.num_envs,), device=self.device)
        self.current_distances = torch.zeros((self.num_envs,), device=self.device)

        self.prev_forward_speed = torch.zeros((self.num_envs,), device=self.device)

        self.source_obs = torch.zeros((self.num_envs, 15), device=self.device)
        self.root_quat_w = torch.zeros((self.num_envs, 4), device=self.device)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device)
        self.joint_vel = torch.zeros((self.num_envs, 2), device=self.device)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device)
        self.root_pos_env = torch.zeros((self.num_envs, 3), device=self.device)
        self.noisy_root_pos_env = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_pos = torch.tensor([16, 16, 0], device=self.device).expand(self.num_envs, 3)

        self.lidar_data = self.scene["simulate_lidar"].data
        self.lidar_hit_pos = torch.zeros((self.num_envs, 20, 3), device=self.device)

        self.max_episode_length = 20000
        self.max_contact_steps = 100
        self.fall_threshold_normalized = 0.9
        self.goal_radius_m = 1.0

        self.init_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.prev_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.prev_prev_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)

        self.noise_scale = noise_scale
        # ---- obs noise states (ONLY for balance 5 dims) ----
        self.obs_bias_5 = torch.zeros((self.num_envs, 5), device=self.device)
        self.obs_drift_5 = torch.zeros((self.num_envs, 5), device=self.device)
        self.balance_colored_noise = torch.zeros((self.num_envs, 5), device=self.device)

        # Action gain and bias
        self.act_bias = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.act_gain = torch.ones((self.num_envs, self.num_actions), device=self.device)
        self.pre_manager_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)

        self.reward_components = {
            # Balance相关
            "pitch_penalty": torch.zeros(self.num_envs, device=self.device),
            "pitch_ang_vel_penalty": torch.zeros(self.num_envs, device=self.device),
            "yaw_ang_vel_penalty": torch.zeros(self.num_envs, device=self.device),
            "wheel_vel_diff_penalty": torch.zeros(self.num_envs, device=self.device),
            # Navigation相关
            "collision_penalty": torch.zeros(self.num_envs, device=self.device),
            "lidar_penalty": torch.zeros(self.num_envs, device=self.device),
            "distance_reward": torch.zeros(self.num_envs, device=self.device),
            "orientation_reward": torch.zeros(self.num_envs, device=self.device),
            "reach_reward": torch.zeros(self.num_envs, device=self.device),
            "action_jump_penalty": torch.zeros(self.num_envs, device=self.device),
            "energy_penalty": torch.zeros(self.num_envs, device=self.device),
            "time_penalty": torch.zeros(self.num_envs, device=self.device),
            # 总奖励
            "total": torch.zeros(self.num_envs, device=self.device),
        }
        self.success_history = [deque(maxlen=5) for _ in range(self.num_envs)]
        self.avg_success_rate = 0.0
        self.disturbance_steps = torch.zeros((self.num_envs, 10), device=self.device, dtype=torch.long)
        self._reset_disturbance_schedule(torch.arange(self.num_envs, device=self.device))
        self.initialize_reward_parameters()

        self.reset()

    def __del__(self):
        self.close()

    """
    Properties.
    """

    @property
    def num_envs(self) -> int:
        return self.scene.num_envs

    @property
    def physics_dt(self) -> float:
        return self.cfg.sim.dt

    @property
    def step_dt(self) -> float:
        return self.cfg.sim.dt * self.cfg.decimation

    @property
    def device(self):
        return self.sim.device

    """
    Operations - Setup.
    """

    def load_managers(self):
        self.action_manager = ActionManager(self.cfg.actions, self)
        self.observation_manager = ObservationManager(self.cfg.observations, self)
        self.event_manager = EventManager(self.cfg.events, self)
        if self.__class__ == BalanceNaviEnv and "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

    """
    Operations - MDP.
    """

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> torch.Tensor:
        # set the seed
        if seed is not None:
            self.seed(seed)
        if self.sim.has_rtx_sensors() and self.cfg.rerender_on_reset:
            self.sim.render()
        self.reset_buf[:] = True
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self._update_observations()
        return self.actor_obs

    def get_observations(self):
        self.extras["observations"]["critic"] = self.critic_obs
        return self.actor_obs, self.extras

    def quat_to_euler(self, quat):
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x**2 + y**2))
        pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y**2 + z**2))
        euler_angles = torch.stack((roll, pitch, yaw), dim=-1)
        return euler_angles

    def get_joint_vel(self):
        self.joint_vel = self.source_obs[:, :2]

    def get_cur_pos(self):
        self.root_pos_env = self.source_obs[:, 2:5]

    def get_root_quat(self):
        self.root_quat_w = self.source_obs[:, 5:9]

    def get_base_ang_vel(self):
        self.base_ang_vel = self.source_obs[:, 9:12]

    def get_base_lin_vel(self):
        self.base_lin_vel = self.source_obs[:, 12:15]

    def calculate_cur_pos(self):
        self.get_cur_pos()
        update_mask = ((self.episode_length_buf % 10) == 0) & (self.episode_length_buf > 0)
        if update_mask.any():
            envs_to_update = update_mask.nonzero(as_tuple=False).flatten()
            self.noisy_root_pos_env[envs_to_update] = (
                self.root_pos_env[envs_to_update] + torch.randn_like(self.root_pos_env[envs_to_update]) * 0.3
            )

    def calculate_pitch(self):
        self.get_root_quat()
        euler_angles = self.quat_to_euler(self.root_quat_w)
        self.pitch_rad = euler_angles[:, 1]
        self.normalized_pitch = torch.clip(self.pitch_rad, -0.5 * np.pi, 0.5 * np.pi) / (0.5 * np.pi)

    def calculate_ang_vel(self):
        self.get_base_ang_vel()
        self.pitch_rate = self.base_ang_vel[:, 1]
        self.yaw_rate = self.base_ang_vel[:, 2]

    def calculate_wheel_vel(self):
        self.get_joint_vel()
        self.left_wheel_rate = self.joint_vel[:, 0]
        self.right_wheel_rate = self.joint_vel[:, 1]

    def quat_to_vector(self, quat):
        matrix_list = matrix_from_quat(quat)
        result = matrix_list[:, [0, 1, 2], 0]
        return result

    def calculate_vector(self):
        self.front_vector = self.quat_to_vector(self.root_quat_w)[:, :2]
        self.to_end_vector = self.target_pos[:, :2] - self.root_pos_env[:, :2]  # 形状: (num_envs, 2)
        self.to_end_vector_noise = self.target_pos[:, :2] - self.noisy_root_pos_env[:, :2]

    def calculate_angle(self):
        self.calculate_vector()
        dot_product = (self.front_vector * self.to_end_vector).sum(dim=1)
        norm_front = torch.norm(self.front_vector, dim=1)
        norm_to_end = torch.norm(self.to_end_vector, dim=1)
        self.heading_cosine = dot_product / (norm_front * norm_to_end)
        dot_product_noise = (self.front_vector * self.to_end_vector_noise).sum(dim=1)
        norm_front_noise = torch.norm(self.front_vector, dim=1)
        norm_to_end_noise = torch.norm(self.to_end_vector_noise, dim=1)
        self.noisy_heading_cosine = dot_product_noise / (norm_front_noise * norm_to_end_noise)

    def calculate_distance(self):
        diff = self.root_pos_env - self.target_pos
        self.current_distances = torch.norm(diff, p=2, dim=1)
        diff_noise = self.noisy_root_pos_env - self.target_pos
        self.current_distances_noise = torch.norm(diff_noise, p=2, dim=1)

    def get_lidar_data(self):
        self.lidar_data = self.scene["simulate_lidar"].data

    def calculate_lidar_data(self):
        self.get_lidar_data()
        self.lidar_hit_pos = self.lidar_data.ray_hits_w
        pos_w = self.lidar_data.pos_w
        invalid_points = torch.any(torch.isnan(self.lidar_hit_pos), dim=-1) | torch.any(
            torch.isinf(self.lidar_hit_pos), dim=-1
        )
        diff = self.lidar_hit_pos - pos_w.unsqueeze(1)
        distances = torch.norm(diff, dim=-1)
        self.lidar_distance = torch.clip(
            torch.where(invalid_points, torch.tensor(2.0, device=self.lidar_hit_pos.device), distances), 0.0, 2.0
        )
        self.noisy_lidar_ranges = torch.clip(
            self.lidar_distance + torch.randn_like(self.lidar_distance) * 0.03, 0.0, 2.0
        )

    def calculate_forward_speed(self):
        asset = self.scene["robot"]
        v_w = asset.data.root_lin_vel_w
        q = asset.data.root_quat_w
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        fx = 1.0 - 2.0 * (y * y + z * z)
        fy = 2.0 * (x * y + w * z)
        fz = 2.0 * (x * z - w * y)
        f_w = torch.stack([fx, fy, fz], dim=1)
        v_xy = v_w.clone()
        v_xy[:, 2] = 0.0
        f_xy = f_w.clone()
        f_xy[:, 2] = 0.0
        norm = torch.linalg.norm(f_xy[:, 0:2], dim=1).clamp(min=1e-6)
        f_xy[:, 0] /= norm
        f_xy[:, 1] /= norm
        self.forward_speed = v_xy[:, 0] * f_xy[:, 0] + v_xy[:, 1] * f_xy[:, 1]

    def get_collision_forces(self):
        self.collision_forces = torch.max(self.scene["contact_forces"].data.net_forces_w, dim=1)[0]

    def count_contact_steps(self):
        collision_mask = torch.any(self.collision_forces != 0, dim=-1)
        self.contact_steps += collision_mask.int()

    def _update_observations(self):
        self.calculate_cur_pos()
        self.calculate_pitch()
        self.calculate_ang_vel()
        self.calculate_wheel_vel()
        self.calculate_lidar_data()
        self.calculate_forward_speed()
        self.calculate_angle()
        self.calculate_distance()
        bal_true = torch.cat(
            (
                self.normalized_pitch.unsqueeze(1),
                self.pitch_rate.unsqueeze(1),
                self.yaw_rate.unsqueeze(1),
                self.left_wheel_rate.unsqueeze(1),
                self.right_wheel_rate.unsqueeze(1),
            ),
            dim=1,
        )

        # ---------- add noise ONLY to balance 5 dims: bias + drift + AR(1) ----------
        s = self.noise_scale / 0.02
        rho = 0.9
        target_std_5 = torch.tensor([0.02, 0.05, 0.05, 0.05, 0.05], device=self.device).unsqueeze(0) * s
        sigma_step_5 = target_std_5 * torch.sqrt(torch.tensor(1.0 - rho * rho, device=self.device))
        self.balance_colored_noise = (
            rho * self.balance_colored_noise + torch.randn_like(self.balance_colored_noise) * sigma_step_5
        )
        drift_step_5 = torch.tensor([0.0002, 0.0005, 0.0005, 0.001, 0.001], device=self.device).unsqueeze(0) * s
        self.obs_drift_5 = self.obs_drift_5 + torch.randn_like(self.obs_drift_5) * drift_step_5
        bal_noisy = bal_true + self.obs_bias_5 + self.obs_drift_5 + self.balance_colored_noise  # (N,5)
        # ---------- use YOUR already-made noisy lidar / localization-derived noisy distance & angle ----------
        # lidar: you already compute self.noisy_lidar_ranges (white noise)
        lidar_used = self.noisy_lidar_ranges  # (N,20)

        # distance/angle: you already compute *_noise based on noisy_root_pos_env
        dist_used = self.current_distances_noise.unsqueeze(1)  # (N,1)
        cos_used = self.noisy_heading_cosine.unsqueeze(1)  # (N,1)

        # ---------- final actor obs (noisy) ----------
        obs_noisy = torch.cat((bal_noisy, lidar_used, dist_used, cos_used), dim=1)  # (N,27)
        self.actor_obs = obs_noisy
        obs_true = torch.cat(
            (
                bal_true,
                self.lidar_distance,  # clean lidar
                self.current_distances.unsqueeze(1),  # clean distance
                self.heading_cosine.unsqueeze(1),  # clean cos
            ),
            dim=1,
        )
        self.critic_obs = torch.cat([obs_true, self.forward_speed.unsqueeze(1)], dim=1)
        self.extras = {"observations": {"critic": self.critic_obs}}

    def step(self, action):
        info = ""
        self.prev_prev_actions = self.prev_actions.clone()
        self.prev_actions = self.actions.clone()
        self.actions = action
        if self.num_envs > 1:
            self._manage_disturbances()

        deadzone = 0.1 / 1.2
        exec_nominal = torch.where(torch.abs(self.actions) < deadzone, 0.0, self.actions)
        exec_actions = self.act_gain * exec_nominal + self.act_bias
        exec_actions = torch.where(torch.abs(exec_actions) < deadzone, 0.0, exec_actions)
        self.action_manager.process_action(exec_actions.to(self.device))
        self.pre_manager_actions = exec_actions.detach()

        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.get_collision_forces()
        self.count_contact_steps()
        self.episode_length_buf += 1
        self.source_obs = self.observation_manager.compute()["policy"]
        self._update_observations()
        self._calculate_reward()

        self.prev_distances = self.current_distances
        self.prev_pos_env = self.root_pos_env

        episode_reset_idx = self.episode_length_buf > self.max_episode_length
        fall_reset_idx = torch.abs(self.normalized_pitch) > self.fall_threshold_normalized
        collision_reset_idx = self.contact_steps > self.max_contact_steps
        reach_reset_idx = self.current_distances < self.goal_radius_m

        if self.num_envs == 1:
            if episode_reset_idx:
                info = "Out of time"
            if fall_reset_idx:
                info = "Fall"
            if collision_reset_idx:
                info = "Collision"
            if reach_reset_idx:
                info = "Reach goal"
            # Keep critic observations in extras. The fifth return value carries the reason.
        self.reset_buf = episode_reset_idx | fall_reset_idx | collision_reset_idx | reach_reset_idx
        done_envs = self.reset_buf.nonzero(as_tuple=False).flatten()
        for env in done_envs:
            if reach_reset_idx[env]:
                self.success_history[env].append(1)
            else:
                self.success_history[env].append(0)

        rates = []
        for q in self.success_history:
            if len(q) > 0:
                rates.append(sum(q) / len(q))
        self.avg_success_rate = float(sum(rates) / len(rates)) if rates else 0.0

        self._reset_idx(done_envs)
        self.prev_forward_speed = self.forward_speed.detach().clone()

        return self.actor_obs, self.reward_components, self.reset_buf, self.extras, info

    def set_target_pos(self, target_pos):
        self.target_pos = target_pos

    def calculate_full_distance(self):
        diff = self.initial_pos_env - self.target_pos
        self.full_distances = torch.norm(diff, p=2, dim=1)

    @staticmethod
    def seed(seed: int = -1) -> int:
        try:
            import omni.replicator.core as rep

            rep.set_global_seed(seed)
        except ModuleNotFoundError:
            pass
        return torch_utils.set_seed(seed)

    def close(self):
        if not self._is_closed:
            del self.viewport_camera_controller
            del self.action_manager
            del self.observation_manager
            del self.event_manager
            del self.scene
            self.sim.clear_all_callbacks()
            self.sim.clear_instance()
            if self._window is not None:
                self._window = None
            self._is_closed = True

    """
    Helper functions.
    """

    def _reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return
        self._reset_disturbance_schedule(envs_idx)
        if "reset" in self.event_manager.available_modes:
            env_step_count = self._sim_step_counter // self.cfg.decimation
            self.event_manager.apply(mode="reset", env_ids=envs_idx, global_env_step_count=env_step_count)
        self.episode_length_buf[envs_idx] = 0
        self.contact_steps[envs_idx] = 0
        full_obs = self.observation_manager.compute()["policy"]
        self.source_obs[envs_idx] = full_obs[envs_idx]  # 仅更新被重置的环境
        self.get_cur_pos()
        self.initial_pos_env[envs_idx] = self.root_pos_env[envs_idx]
        self.calculate_full_distance()
        self.prev_distances[envs_idx] = self.full_distances[envs_idx]
        self.actions[envs_idx] = self.init_actions[envs_idx]
        self.prev_actions[envs_idx] = self.init_actions[envs_idx]
        self.prev_prev_actions[envs_idx] = self.init_actions[envs_idx]
        s = self.noise_scale / 0.02

        # ---- balance 5 dims: bias + drift + colored ----
        self.obs_bias_5[envs_idx] = 0.0
        self.obs_bias_5[envs_idx, 0] = torch.randn(len(envs_idx), device=self.device) * (0.01 * s)  # pitch
        self.obs_bias_5[envs_idx, 1] = torch.randn(len(envs_idx), device=self.device) * (0.03 * s)  # pitch rate
        self.obs_bias_5[envs_idx, 2] = torch.randn(len(envs_idx), device=self.device) * (0.03 * s)  # yaw rate
        self.obs_bias_5[envs_idx, 3] = torch.randn(len(envs_idx), device=self.device) * (0.05 * s)  # wl
        self.obs_bias_5[envs_idx, 4] = torch.randn(len(envs_idx), device=self.device) * (0.05 * s)  # wr

        self.obs_drift_5[envs_idx] = 0.0
        self.balance_colored_noise[envs_idx] = 0.0

        self.act_bias[envs_idx] = torch.randn((len(envs_idx), self.num_actions), device=self.device) * (0.01 * s)
        self.act_gain[envs_idx] = 1.0 + torch.randn((len(envs_idx), self.num_actions), device=self.device) * (0.01 * s)

        self._update_observations()

    def _manage_disturbances(self):
        s = self.noise_scale / 0.02
        current_steps = self.episode_length_buf
        for env_id in range(self.num_envs):
            if current_steps[env_id] in self.disturbance_steps[env_id]:
                possibility = np.random.random()
                if possibility < 0.3:
                    random_linear_vel = torch.zeros((1, 3), device=self.device)
                    random_linear_vel[:, :1] = torch.randn((1, 1), device=self.device) * 0.5
                    random_angular_vel = torch.zeros((1, 3), device=self.device)
                elif possibility < 0.6:
                    random_linear_vel = torch.zeros((1, 3), device=self.device)
                    random_angular_vel = torch.zeros((1, 3), device=self.device)
                    random_angular_vel[:, 1:] = torch.randn((1, 2), device=self.device) * 2.5
                else:
                    random_linear_vel = torch.zeros((1, 3), device=self.device)
                    random_linear_vel[:, :1] = torch.randn((1, 1), device=self.device) * 0.5
                    random_angular_vel = torch.zeros((1, 3), device=self.device)
                    random_angular_vel[:, 1:] = torch.randn((1, 2), device=self.device) * 2.5

                random_velocity = torch.cat([random_linear_vel, random_angular_vel], dim=1) * s
                self.scene.articulations["robot"].write_root_velocity_to_sim(
                    random_velocity, torch.tensor([env_id], device=self.device)
                )

    def _reset_disturbance_schedule(self, env_ids):
        if len(env_ids) == 0:
            return
        self.disturbance_steps[env_ids] = torch.randint(
            low=0, high=self.max_episode_length, size=(len(env_ids), 10), device=self.device, dtype=torch.long
        )

    # SDOC reward terms. Pitch is normalized by pi/2 before applying the 7-degree breakpoint.
    def pitch_penalty(self):
        # normalized_pitch = pitch / (0.5*pi)
        safe_pitch = (7.0 * np.pi / 180.0) / (0.5 * np.pi)
        abs_p = torch.abs(self.normalized_pitch)

        # inside small, outside large
        k_in = 1.0
        k_out = 4.0

        inside = torch.minimum(abs_p, torch.tensor(safe_pitch, device=self.device))
        outside = torch.clamp(abs_p - safe_pitch, min=0.0)
        return -(k_in * inside + k_out * outside)

    def pitch_ang_vel_penalty(self):
        return -torch.abs(self.pitch_rate)

    def yaw_ang_vel_penalty(self):
        return -(self.yaw_rate * self.yaw_rate)

    def collision_penalty(self):
        return -1.0 * (self.collision_forces != 0).any(dim=1).float()

    def safe_distance_penalty(self):
        safe_distance = 0.5
        min_lidar_distance = torch.min(self.lidar_distance[:, 6:14], dim=1).values
        return -torch.clamp(safe_distance - min_lidar_distance, min=0.0) / safe_distance

    def distance_reward(self):
        return self.prev_distances - self.current_distances

    def orientation_reward(self):
        return self.heading_cosine.squeeze()

    def reach_reward(self):
        return torch.where(self.current_distances < self.goal_radius_m, 1.0, 0.0)

    def action_smooth_penalty(self):
        return -torch.norm(self.actions - self.prev_actions, dim=1)

    def calculate_beta(self):
        return torch.clamp(torch.abs(self.normalized_pitch), 0.0, 1.0)

    # -------------------------
    # speed cap penalty: only when |v| > v_max
    # -------------------------
    def speed_limit_penalty(self):
        v = torch.abs(self.forward_speed)
        over = torch.clamp(v - self.v_max, min=0.0)
        return -(over * over)

    # -------------------------
    # gates for energy injection
    # 1) near speed cap => discourage injection
    # 2) near obstacle  => discourage injection
    # final gate uses AND-style: must be near speed cap, and (near obstacle OR very close to cap band)
    # -------------------------
    def _gate_by_speed_cap(self):
        v = torch.abs(self.forward_speed)
        v_lo = self.v_gate_lo * self.v_max
        v_hi = self.v_gate_hi * self.v_max
        g = (v - v_lo) / (v_hi - v_lo + 1e-6)
        return torch.clamp(g, 0.0, 1.0)

    def _gate_by_obstacle(self):
        safe_d = self.safe_distance_gate
        hard_d = self.obstacle_hard_gate
        min_front = torch.min(self.lidar_distance[:, 6:14], dim=1).values
        g = (safe_d - min_front) / (safe_d - hard_d + 1e-6)
        return torch.clamp(g, 0.0, 1.0)

    def pos_acc_penalty(self):
        # only penalize "getting faster" (|v| increases)
        dv = torch.abs(self.forward_speed) - torch.abs(self.prev_forward_speed)
        pos = torch.relu(dv)

        g_v = self._gate_by_speed_cap()  # 0..1
        g_o = self._gate_by_obstacle()  # 0..1

        # AND-style gating:
        # - must be near speed cap (g_v)
        # - and also (near obstacle) OR (very near cap band)
        near_cap_hard = (torch.abs(self.forward_speed) > (self.v_gate_hard * self.v_max)).float()
        g = g_v * torch.clamp(g_o + near_cap_hard, 0.0, 1.0)

        return -(g * pos * pos)

    # -------------------------
    # -------------------------
    def initialize_reward_parameters(self):
        self.pitch_penalty_weight = 3.0
        self.pitch_ang_vel_penalty_weight = 0.1
        self.yaw_ang_vel_penalty_weight = 0.07
        self.collision_penalty_weight = 1.0
        self.safe_distance_penalty_weight = 1.0
        self.distance_reward_weight = 15
        self.orientation_reward_weight = 0.05
        self.reach_reward_weight = 5
        self.action_smooth_penalty_weight = 0.03

        # new: speed cap
        self.v_max = 0.2
        self.speed_limit_penalty_weight = 2.0

        # new: continuous injection
        self.pos_acc_penalty_weight = 10

        # gate params
        self.v_gate_lo = 0.80  # start gating near 0.8*v_max
        self.v_gate_hi = 0.95  # full gating near 0.95*v_max
        self.v_gate_hard = 0.98  # "very near cap" hard flag

        # obstacle gate (keep your semantics)
        self.safe_distance_gate = 0.5
        self.obstacle_hard_gate = 0.25

    def _calculate_reward(self):
        # ---- balance ----
        pitch_penalty = self.pitch_penalty() * self.pitch_penalty_weight
        pitch_ang_vel_penalty = self.pitch_ang_vel_penalty() * self.pitch_ang_vel_penalty_weight
        yaw_ang_vel_penalty = self.yaw_ang_vel_penalty() * self.yaw_ang_vel_penalty_weight
        balance_reward = 1.0 + pitch_penalty + pitch_ang_vel_penalty + yaw_ang_vel_penalty

        # ---- navigation base ----
        collision_penalty = self.collision_penalty() * self.collision_penalty_weight
        safe_distance_penalty = self.safe_distance_penalty() * self.safe_distance_penalty_weight
        distance_reward = self.distance_reward() * self.distance_reward_weight
        orientation_reward = self.orientation_reward() * self.orientation_reward_weight
        reach_reward = self.reach_reward() * self.reach_reward_weight
        action_smooth_penalty = self.action_smooth_penalty() * self.action_smooth_penalty_weight

        speed_limit_penalty = self.speed_limit_penalty() * self.speed_limit_penalty_weight
        pos_acc_penalty = self.pos_acc_penalty() * self.pos_acc_penalty_weight

        navigation_reward = (
            collision_penalty
            + safe_distance_penalty
            + distance_reward
            + orientation_reward
            + reach_reward
            + action_smooth_penalty
            + pitch_ang_vel_penalty
            + yaw_ang_vel_penalty * 0.5
        )

        beta = self.calculate_beta()
        total_reward = balance_reward * beta + navigation_reward * (1.0 - beta) + speed_limit_penalty + pos_acc_penalty

        self.reward_components.update(
            {
                "pitch_penalty": pitch_penalty,
                "pitch_ang_vel_penalty": pitch_ang_vel_penalty,
                "yaw_ang_vel_penalty": yaw_ang_vel_penalty,
                "collision_penalty": collision_penalty,
                "lidar_penalty": safe_distance_penalty,
                "distance_reward": distance_reward,
                "orientation_reward": orientation_reward,
                "reach_reward": reach_reward,
                "action_jump_penalty": action_smooth_penalty,
                "speed_limit_penalty": speed_limit_penalty,
                "pos_acc_penalty": pos_acc_penalty,
                "total": total_reward,
            }
        )

        self.mean_abs_pitch = torch.mean(torch.abs(self.pitch_rad)).item()
        self.mean_abs_deg = self.mean_abs_pitch * 180 / np.pi

        return total_reward
