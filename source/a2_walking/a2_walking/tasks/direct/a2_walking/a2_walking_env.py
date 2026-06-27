# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
A2 Walking Task — Direct Workflow RL Environment.

Trains the AGIBOT A2's 12 leg joints to track a forward velocity command.
The waist, head, and arms are passively held by their implicit PD actuators.

Key design decisions:
    - Position targets (not torques): the policy outputs offsets from a
      default standing pose. This matches the HAL interface on the real A2,
      which accepts position targets over ROS2.
    - Reward is dominated by velocity tracking (exponential decay of error)
      with penalties for energy use, jerkiness, and falling.
"""

from __future__ import annotations

from typing import Tuple

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import sample_uniform, quat_apply_inverse

from .a2_walking_env_cfg import A2WalkingEnvCfg


class A2WalkingEnv(DirectRLEnv):
    cfg: A2WalkingEnvCfg

    def __init__(self, cfg: A2WalkingEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # ── Resolve joint indices for the 12 leg joints ──
        self._leg_joint_ids, _ = self.robot.find_joints(self.cfg.leg_joint_names)

        # ── Action buffers ──
        self._previous_actions = torch.zeros(
            self.num_envs, self.cfg.action_space, device=self.device
        )
        self._actions = torch.zeros(
            self.num_envs, self.cfg.action_space, device=self.device
        )

        # ── Velocity commands: [vx, vy, yaw_rate] per environment ──
        self._velocity_commands = torch.zeros(self.num_envs, 3, device=self.device)
        self._resample_velocity_commands(
            torch.arange(self.num_envs, device=self.device)
        )

        # ── Gravity vector (world frame) for projection into base frame ──
        self._gravity_vec = torch.tensor(
            [0.0, 0.0, -1.0], device=self.device
        ).repeat(self.num_envs, 1)

        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "total_reward",
                "track_lin_vel_xy_exp",
                "track_ang_vel_z_exp",
                "lin_vel_z_l2",
                "ang_vel_xy_l2",
                "joint_torques_l2",
                "action_rate_l2",
                "stall",
                "alive",
            ]
        }

    # ==================================================================
    # Scene setup
    # ==================================================================
    def _setup_scene(self):
        #actually gets called on "super().__init__(cfg, render_mode, **kwargs)"
        self.robot = Articulation(self.cfg.robot)

        # Ground plane
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        # Clone parallel environments
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(
                global_prim_paths=[self.cfg.terrain.prim_path]
            )

        # Register the robot articulation with the scene
        self.scene.articulations["robot"] = self.robot

        # Lighting
        light_cfg = sim_utils.DomeLightCfg(
            intensity=2000.0, color=(0.75, 0.75, 0.75)
        )
        light_cfg.func("/World/Light", light_cfg)

    # ==================================================================
    # Actions
    # ==================================================================
    def _pre_physics_step(self, actions: torch.Tensor):
        """Called once per RL step, before any physics substeps."""
        self._previous_actions = self._actions.clone()
        self._actions = actions.clone()

    def _apply_action(self):
        """Called `decimation` times per RL step (once per physics substep).

        The policy outputs position offsets in [-1, 1]. We scale them and
        add to the default standing pose to get absolute position targets.
        """
        default_pos = self.robot.data.default_joint_pos[:, self._leg_joint_ids]
        targets = default_pos + self.cfg.action_scale * self._actions
        self.robot.set_joint_position_target(targets, joint_ids=self._leg_joint_ids)

    # ==================================================================
    # Observations (45-dimensional)
    # ==================================================================
    def _get_observations(self) -> dict:
        # Base angular velocity in the robot's own frame
        base_ang_vel = quat_apply_inverse(
            self.robot.data.root_quat_w,
            self.robot.data.root_ang_vel_w,
        )

        # Gravity vector projected into the robot's base frame.
        # When standing upright this is [0, 0, -1]; when tilted
        # the x/y components tell the policy how much it's leaning.
        projected_gravity = quat_apply_inverse(
            self.robot.data.root_quat_w,
            self._gravity_vec,
        )

        # Leg joint states
        leg_joint_pos = self.robot.data.joint_pos[:, self._leg_joint_ids]
        leg_joint_vel = self.robot.data.joint_vel[:, self._leg_joint_ids]

        obs = torch.cat(
            [
                base_ang_vel,             # (N, 3)  — roll/pitch/yaw rates
                projected_gravity,        # (N, 3)  — tilt sensing
                self._velocity_commands,  # (N, 3)  — what we want the robot to do
                leg_joint_pos,            # (N, 12) — where the joints are
                leg_joint_vel,            # (N, 12) — how fast they're moving
                self._previous_actions,   # (N, 12) — smoothness signal
            ],
            dim=-1,
        )  # total: 45

        return {"policy": obs}

    # ==================================================================
    # Rewards
    # ==================================================================
    def _get_rewards(self) -> torch.Tensor:
        base_lin_vel = quat_apply_inverse(
            self.robot.data.root_quat_w,
            self.robot.data.root_lin_vel_w,
        )
        base_ang_vel = quat_apply_inverse(
            self.robot.data.root_quat_w,
            self.robot.data.root_ang_vel_w,
        )

        reward_terms = get_reward_terms_dict(
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            joint_torques=self.robot.data.applied_torque[:, self._leg_joint_ids],
            actions=self._actions,
            previous_actions=self._previous_actions,
            velocity_commands=self._velocity_commands,
            reset_terminated=self.reset_terminated,
            rew_lin_vel_xy_scale=self.cfg.rew_lin_vel_xy_scale,
            rew_ang_vel_z_scale=self.cfg.rew_ang_vel_z_scale,
            pen_lin_vel_z_scale=self.cfg.pen_lin_vel_z_scale,
            pen_ang_vel_xy_scale=self.cfg.pen_ang_vel_xy_scale,
            pen_joint_torque_scale=self.cfg.pen_joint_torque_scale,
            pen_action_rate_scale=self.cfg.pen_action_rate_scale,
            pen_stall_scale=self.cfg.pen_stall_scale,
            rew_alive_scale=self.cfg.rew_alive_scale,
        )
        reward = torch.sum(torch.stack(list(reward_terms.values())), dim=0)

        if hasattr(self, "_episode_sums"):
            self._episode_sums["total_reward"] += reward
            for key, value in reward_terms.items():
                self._episode_sums[key] += value

        return reward

    # ==================================================================
    # Dones (termination + timeout)
    # ==================================================================
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Terminate if the root link drops too low (robot fell over)
        torso_height = self.robot.data.root_pos_w[:, 2]
        fell = torso_height < self.cfg.termination_height

        return fell, time_out

    # ==================================================================
    # Reset
    # ==================================================================
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # Reset joints to the default standing pose. Keep pose noise off while
        # learning the first gait so random foot angles cannot become a crutch.
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        if self.cfg.reset_joint_noise_scale > 0.0:
            joint_pos += torch.randn_like(joint_pos) * self.cfg.reset_joint_noise_scale
        joint_vel = torch.zeros_like(joint_pos)

        # Reset root (base link) to default position in each env
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Clear action history for reset envs
        self._previous_actions[env_ids] = 0.0
        self._actions[env_ids] = 0.0

        # Give each reset env a fresh random velocity command
        self._resample_velocity_commands(env_ids)

        if hasattr(self, "_episode_sums") and not getattr(self, "_skip_base_episode_logging", False):
            extras = {}
            for key, value in self._episode_sums.items():
                extras[f"Episode_Reward/{key}"] = torch.mean(value[env_ids]) / self.max_episode_length_s
                value[env_ids] = 0.0
            extras["Episode_Termination/fell_below_height"] = torch.count_nonzero(
                self.reset_terminated[env_ids]
            ).item()
            extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()

            self.extras["log"] = self.extras.get("log", {})
            self.extras["log"].update(extras)

    # ==================================================================
    # Helpers
    # ==================================================================
    def _resample_velocity_commands(self, env_ids: torch.Tensor):
        """Sample a random velocity command for each environment in env_ids."""
        n = len(env_ids)
        self._velocity_commands[env_ids, 0] = sample_uniform(
            self.cfg.lin_vel_x_range[0],
            self.cfg.lin_vel_x_range[1],
            (n,),
            device=self.device,
        )
        self._velocity_commands[env_ids, 1] = sample_uniform(
            self.cfg.lin_vel_y_range[0],
            self.cfg.lin_vel_y_range[1],
            (n,),
            device=self.device,
        )
        self._velocity_commands[env_ids, 2] = sample_uniform(
            self.cfg.ang_vel_z_range[0],
            self.cfg.ang_vel_z_range[1],
            (n,),
            device=self.device,
        )


# ======================================================================
# JIT-compiled reward function (runs on GPU, called every step)
# ======================================================================
@torch.jit.script
def compute_reward_terms(
    base_lin_vel: torch.Tensor,
    base_ang_vel: torch.Tensor,
    joint_torques: torch.Tensor,
    actions: torch.Tensor,
    previous_actions: torch.Tensor,
    velocity_commands: torch.Tensor,
    reset_terminated: torch.Tensor,
    rew_lin_vel_xy_scale: float,
    rew_ang_vel_z_scale: float,
    pen_lin_vel_z_scale: float,
    pen_ang_vel_xy_scale: float,
    pen_joint_torque_scale: float,
    pen_action_rate_scale: float,
    pen_stall_scale: float,
    rew_alive_scale: float,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute base reward terms using only torch ops for GPU acceleration.

    Expects velocities already in the robot base frame (caller uses
    quat_apply_inverse before invoking this function).
    """
    # ── Velocity tracking rewards ──
    lin_vel_error = (velocity_commands[:, 0] - base_lin_vel[:, 0]) ** 2 + (
        velocity_commands[:, 1] - base_lin_vel[:, 1]
    ) ** 2
    ang_vel_error = (velocity_commands[:, 2] - base_ang_vel[:, 2]) ** 2

    rew_lin_vel = torch.exp(-lin_vel_error / 0.25) * rew_lin_vel_xy_scale
    rew_ang_vel = torch.exp(-ang_vel_error / 0.25) * rew_ang_vel_z_scale

    # ── Penalties ──
    pen_lin_vel_z = base_lin_vel[:, 2] ** 2 * pen_lin_vel_z_scale
    pen_ang_vel_xy = (base_ang_vel[:, 0] ** 2 + base_ang_vel[:, 1] ** 2) * pen_ang_vel_xy_scale
    pen_torque = torch.sum(joint_torques**2, dim=1) * pen_joint_torque_scale
    pen_action_rate = (
        torch.sum((actions - previous_actions) ** 2, dim=1) * pen_action_rate_scale
    )
    commanded_forward = velocity_commands[:, 0] > 0.1
    stalled = base_lin_vel[:, 0] < 0.05
    pen_stall = (commanded_forward & stalled).float() * pen_stall_scale

    # ── Alive bonus (zeroed for terminated envs) ──
    rew_alive = rew_alive_scale * (1.0 - reset_terminated.float())

    return (
        rew_lin_vel,
        rew_ang_vel,
        pen_lin_vel_z,
        pen_ang_vel_xy,
        pen_torque,
        pen_action_rate,
        pen_stall,
        rew_alive,
    )


def get_reward_terms_dict(
    base_lin_vel: torch.Tensor,
    base_ang_vel: torch.Tensor,
    joint_torques: torch.Tensor,
    actions: torch.Tensor,
    previous_actions: torch.Tensor,
    velocity_commands: torch.Tensor,
    reset_terminated: torch.Tensor,
    rew_lin_vel_xy_scale: float,
    rew_ang_vel_z_scale: float,
    pen_lin_vel_z_scale: float,
    pen_ang_vel_xy_scale: float,
    pen_joint_torque_scale: float,
    pen_action_rate_scale: float,
    pen_stall_scale: float,
    rew_alive_scale: float,
) -> dict[str, torch.Tensor]:
    terms = compute_reward_terms(
        base_lin_vel,
        base_ang_vel,
        joint_torques,
        actions,
        previous_actions,
        velocity_commands,
        reset_terminated,
        rew_lin_vel_xy_scale,
        rew_ang_vel_z_scale,
        pen_lin_vel_z_scale,
        pen_ang_vel_xy_scale,
        pen_joint_torque_scale,
        pen_action_rate_scale,
        pen_stall_scale,
        rew_alive_scale,
    )
    return {
        "track_lin_vel_xy_exp": terms[0],
        "track_ang_vel_z_exp": terms[1],
        "lin_vel_z_l2": terms[2],
        "ang_vel_xy_l2": terms[3],
        "joint_torques_l2": terms[4],
        "action_rate_l2": terms[5],
        "stall": terms[6],
        "alive": terms[7],
    }


@torch.jit.script
def compute_rewards(
    base_lin_vel: torch.Tensor,
    base_ang_vel: torch.Tensor,
    joint_torques: torch.Tensor,
    actions: torch.Tensor,
    previous_actions: torch.Tensor,
    velocity_commands: torch.Tensor,
    reset_terminated: torch.Tensor,
    rew_lin_vel_xy_scale: float,
    rew_ang_vel_z_scale: float,
    pen_lin_vel_z_scale: float,
    pen_ang_vel_xy_scale: float,
    pen_joint_torque_scale: float,
    pen_action_rate_scale: float,
    pen_stall_scale: float,
    rew_alive_scale: float,
) -> torch.Tensor:
    """Compute the summed base reward."""
    terms = compute_reward_terms(
        base_lin_vel,
        base_ang_vel,
        joint_torques,
        actions,
        previous_actions,
        velocity_commands,
        reset_terminated,
        rew_lin_vel_xy_scale,
        rew_ang_vel_z_scale,
        pen_lin_vel_z_scale,
        pen_ang_vel_xy_scale,
        pen_joint_torque_scale,
        pen_action_rate_scale,
        pen_stall_scale,
        rew_alive_scale,
    )

    return terms[0] + terms[1] + terms[2] + terms[3] + terms[4] + terms[5] + terms[6] + terms[7]
