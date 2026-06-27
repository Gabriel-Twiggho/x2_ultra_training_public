# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Berkeley-inspired direct A2 walking environment."""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse

from .a2_walking_berkeley_env_cfg import A2WalkingBerkeleyEnvCfg
from .a2_walking_env import A2WalkingEnv, get_reward_terms_dict


class A2WalkingBerkeleyEnv(A2WalkingEnv):
    """A2 direct task with contact rewards inspired by Berkeley Humanoid."""

    cfg: A2WalkingBerkeleyEnvCfg
    _skip_base_episode_logging = True

    def __init__(self, cfg: A2WalkingBerkeleyEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._contact_foot_body_ids, self._foot_body_names = self._contact_sensor.find_bodies(
            self.cfg.foot_body_names, preserve_order=True
        )
        self._foot_body_ids, _ = self.robot.find_bodies(self._foot_body_names, preserve_order=True)
        self._undesired_contact_body_ids, self._undesired_contact_body_names = self._contact_sensor.find_bodies(
            self.cfg.undesired_contact_body_names, preserve_order=True
        )
        self._joint_deviation_ids, self._joint_deviation_names = self.robot.find_joints(
            self.cfg.joint_deviation_names, preserve_order=True
        )
        self._setup_diagnostic_logging()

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
                "feet_air_time",
                "feet_slide",
                "undesired_contacts",
                "joint_deviation",
                "joint_accel",
                "flat_orientation",
            ]
        }

    def _setup_diagnostic_logging(self):
        """Prepare per-episode diagnostics that do not affect the reward."""
        zeros = lambda: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self._diagnostic_step_count = zeros()
        self._diagnostic_step_sums = {
            key: zeros()
            for key in [
                "forward_tracking_error_abs",
                "forward_tracking_error_sq",
                "actual_forward_velocity",
                "commanded_forward_velocity",
                "feet_slide_speed_raw",
                "undesired_contact_count",
                "flat_orientation_raw",
                "joint_deviation_raw",
                "left_contact_fraction",
                "right_contact_fraction",
                "left_foot_height_mean",
                "right_foot_height_mean",
                "action_clamp_fraction",
            ]
        }
        self._diagnostic_episode_sums = {
            key: zeros()
            for key in [
                "feet_air_time_raw_episode_sum",
                "left_first_contact_events",
                "right_first_contact_events",
            ]
        }
        self._diagnostic_event_sums = {
            key: zeros()
            for key in [
                "feet_air_time_raw_event_mean",
                "left_air_time_mean",
                "right_air_time_mean",
            ]
        }
        self._diagnostic_event_counts = {
            key: zeros()
            for key in [
                "feet_air_time_raw_event_mean",
                "left_air_time_mean",
                "right_air_time_mean",
            ]
        }
        self._diagnostic_contact_speed_sums = {
            key: zeros()
            for key in [
                "left_stance_slip_speed",
                "right_stance_slip_speed",
            ]
        }
        self._diagnostic_contact_speed_counts = {
            key: zeros()
            for key in [
                "left_stance_slip_speed",
                "right_stance_slip_speed",
            ]
        }
        self._diagnostic_max = {
            key: zeros()
            for key in [
                "left_foot_height_max",
                "right_foot_height_max",
            ]
        }

        action_index = {name: idx for idx, name in enumerate(self.cfg.leg_joint_names)}
        self._diagnostic_action_groups = {
            "left_hip_pitch": [action_index["left_hip_pitch_joint"]],
            "left_hip_roll": [action_index["left_hip_roll_joint"]],
            "left_hip_yaw": [action_index["left_hip_yaw_joint"]],
            "left_knee": [action_index["left_knee_joint"]],
            "left_ankle_pitch": [action_index["left_ankle_pitch_joint"]],
            "left_ankle_roll": [action_index["left_ankle_roll_joint"]],
            "right_hip_pitch": [action_index["right_hip_pitch_joint"]],
            "right_hip_roll": [action_index["right_hip_roll_joint"]],
            "right_hip_yaw": [action_index["right_hip_yaw_joint"]],
            "right_knee": [action_index["right_knee_joint"]],
            "right_ankle_pitch": [action_index["right_ankle_pitch_joint"]],
            "right_ankle_roll": [action_index["right_ankle_roll_joint"]],
            "left_hip": [
                action_index["left_hip_pitch_joint"],
                action_index["left_hip_roll_joint"],
                action_index["left_hip_yaw_joint"],
            ],
            "right_hip": [
                action_index["right_hip_pitch_joint"],
                action_index["right_hip_roll_joint"],
                action_index["right_hip_yaw_joint"],
            ],
            "left_ankle": [
                action_index["left_ankle_pitch_joint"],
                action_index["left_ankle_roll_joint"],
            ],
            "right_ankle": [
                action_index["right_ankle_pitch_joint"],
                action_index["right_ankle_roll_joint"],
            ],
            "all_ankle": [
                action_index["left_ankle_pitch_joint"],
                action_index["left_ankle_roll_joint"],
                action_index["right_ankle_pitch_joint"],
                action_index["right_ankle_roll_joint"],
            ],
            "all_hip_knee": [
                action_index["left_hip_pitch_joint"],
                action_index["left_hip_roll_joint"],
                action_index["left_hip_yaw_joint"],
                action_index["left_knee_joint"],
                action_index["right_hip_pitch_joint"],
                action_index["right_hip_roll_joint"],
                action_index["right_hip_yaw_joint"],
                action_index["right_knee_joint"],
            ],
        }
        self._diagnostic_action_sums = {key: zeros() for key in self._diagnostic_action_groups}

    # ==================================================================
    # Scene setup
    # ==================================================================
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot

        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ==================================================================
    # Diagnostics
    # ==================================================================
    def _update_diagnostics(
        self,
        base_lin_vel: torch.Tensor,
        first_contact: torch.Tensor,
        last_air_time: torch.Tensor,
        feet_air_time_raw: torch.Tensor,
        foot_contact: torch.Tensor,
        foot_planar_speed: torch.Tensor,
        undesired_contact: torch.Tensor,
        flat_orientation: torch.Tensor,
        joint_deviation: torch.Tensor,
    ):
        """Accumulate physical diagnostics for TensorBoard logging only."""
        if not hasattr(self, "_diagnostic_step_sums"):
            return

        first_contact_float = first_contact.float()
        foot_contact_float = foot_contact.float()
        forward_error = self._velocity_commands[:, 0] - base_lin_vel[:, 0]
        foot_height = self.robot.data.body_pos_w[:, self._foot_body_ids, 2]

        self._diagnostic_step_count += 1.0
        self._diagnostic_step_sums["forward_tracking_error_abs"] += torch.abs(forward_error)
        self._diagnostic_step_sums["forward_tracking_error_sq"] += forward_error**2
        self._diagnostic_step_sums["actual_forward_velocity"] += base_lin_vel[:, 0]
        self._diagnostic_step_sums["commanded_forward_velocity"] += self._velocity_commands[:, 0]
        self._diagnostic_step_sums["feet_slide_speed_raw"] += torch.sum(
            foot_planar_speed * foot_contact_float, dim=1
        )
        self._diagnostic_step_sums["undesired_contact_count"] += torch.sum(undesired_contact.float(), dim=1)
        self._diagnostic_step_sums["flat_orientation_raw"] += flat_orientation
        self._diagnostic_step_sums["joint_deviation_raw"] += joint_deviation
        self._diagnostic_step_sums["left_contact_fraction"] += foot_contact_float[:, 0]
        self._diagnostic_step_sums["right_contact_fraction"] += foot_contact_float[:, 1]
        self._diagnostic_step_sums["left_foot_height_mean"] += foot_height[:, 0]
        self._diagnostic_step_sums["right_foot_height_mean"] += foot_height[:, 1]
        self._diagnostic_step_sums["action_clamp_fraction"] += torch.mean(
            (torch.abs(self._actions) > 0.98).float(), dim=1
        )

        self._diagnostic_episode_sums["feet_air_time_raw_episode_sum"] += torch.sum(feet_air_time_raw, dim=1)
        self._diagnostic_episode_sums["left_first_contact_events"] += first_contact_float[:, 0]
        self._diagnostic_episode_sums["right_first_contact_events"] += first_contact_float[:, 1]

        first_contact_count = torch.sum(first_contact_float, dim=1)
        self._diagnostic_event_sums["feet_air_time_raw_event_mean"] += torch.sum(feet_air_time_raw, dim=1)
        self._diagnostic_event_counts["feet_air_time_raw_event_mean"] += first_contact_count
        self._diagnostic_event_sums["left_air_time_mean"] += last_air_time[:, 0] * first_contact_float[:, 0]
        self._diagnostic_event_counts["left_air_time_mean"] += first_contact_float[:, 0]
        self._diagnostic_event_sums["right_air_time_mean"] += last_air_time[:, 1] * first_contact_float[:, 1]
        self._diagnostic_event_counts["right_air_time_mean"] += first_contact_float[:, 1]

        self._diagnostic_contact_speed_sums["left_stance_slip_speed"] += (
            foot_planar_speed[:, 0] * foot_contact_float[:, 0]
        )
        self._diagnostic_contact_speed_counts["left_stance_slip_speed"] += foot_contact_float[:, 0]
        self._diagnostic_contact_speed_sums["right_stance_slip_speed"] += (
            foot_planar_speed[:, 1] * foot_contact_float[:, 1]
        )
        self._diagnostic_contact_speed_counts["right_stance_slip_speed"] += foot_contact_float[:, 1]

        self._diagnostic_max["left_foot_height_max"] = torch.maximum(
            self._diagnostic_max["left_foot_height_max"], foot_height[:, 0]
        )
        self._diagnostic_max["right_foot_height_max"] = torch.maximum(
            self._diagnostic_max["right_foot_height_max"], foot_height[:, 1]
        )

        for group_name, action_ids in self._diagnostic_action_groups.items():
            self._diagnostic_action_sums[group_name] += torch.mean(self._actions[:, action_ids] ** 2, dim=1)

    def _add_diagnostics_to_extras(self, env_ids: torch.Tensor, extras: dict[str, torch.Tensor | float]):
        """Write accumulated diagnostics to the extras dict and clear buffers."""
        if not hasattr(self, "_diagnostic_step_sums"):
            return

        step_count = self._diagnostic_step_count[env_ids].clamp_min(1.0)
        for key, value in self._diagnostic_step_sums.items():
            extras[f"Episode_Diagnostics/{key}"] = torch.mean(value[env_ids] / step_count)
            value[env_ids] = 0.0

        for key, value in self._diagnostic_episode_sums.items():
            extras[f"Episode_Diagnostics/{key}"] = torch.mean(value[env_ids])
            value[env_ids] = 0.0

        for key, value in self._diagnostic_event_sums.items():
            event_count = self._diagnostic_event_counts[key][env_ids].clamp_min(1.0)
            extras[f"Episode_Diagnostics/{key}"] = torch.mean(value[env_ids] / event_count)
            value[env_ids] = 0.0
            self._diagnostic_event_counts[key][env_ids] = 0.0

        for key, value in self._diagnostic_contact_speed_sums.items():
            contact_count = self._diagnostic_contact_speed_counts[key][env_ids].clamp_min(1.0)
            extras[f"Episode_Diagnostics/{key}"] = torch.mean(value[env_ids] / contact_count)
            value[env_ids] = 0.0
            self._diagnostic_contact_speed_counts[key][env_ids] = 0.0

        for key, value in self._diagnostic_max.items():
            extras[f"Episode_Diagnostics/{key}"] = torch.mean(value[env_ids])
            value[env_ids] = 0.0

        action_rms_values = {}
        for key, value in self._diagnostic_action_sums.items():
            action_rms = torch.sqrt((value[env_ids] / step_count).clamp_min(0.0))
            action_rms_values[key] = action_rms
            extras[f"Episode_Action_RMS/{key}"] = torch.mean(action_rms)
            value[env_ids] = 0.0

        extras["Episode_Action/ankle_to_hip_knee_rms_ratio"] = torch.mean(
            action_rms_values["all_ankle"] / (action_rms_values["all_hip_knee"] + 1.0e-6)
        )
        extras["Episode_Action/action_clamp_fraction"] = extras["Episode_Diagnostics/action_clamp_fraction"]
        self._diagnostic_step_count[env_ids] = 0.0

    # ==================================================================
    # Rewards
    # ==================================================================
    def _get_rewards(self) -> torch.Tensor:
        # Convert world-frame velocities into the robot's base frame so "forward"
        # always means the robot's local +x direction.
        base_lin_vel = quat_apply_inverse(
            self.robot.data.root_quat_w,
            self.robot.data.root_lin_vel_w,
        )
        base_ang_vel = quat_apply_inverse(
            self.robot.data.root_quat_w,
            self.robot.data.root_ang_vel_w,
        )

        # Start with the baseline direct-task reward terms (velocity tracking,
        # smoothness/energy penalties, alive bonus, stall penalty, ...).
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

        # --- Berkeley-style reward shaping terms (contact + posture) ---
        # Feet air-time reward: give credit when a foot lands after a sufficiently
        # long swing phase (encourages real stepping vs shuffling).
        first_contact = self._contact_sensor.compute_first_contact(self.step_dt)[:, self._contact_foot_body_ids]
        last_air_time = self._contact_sensor.data.last_air_time[:, self._contact_foot_body_ids]
        feet_air_time = (last_air_time - self.cfg.feet_air_time_threshold_min) * first_contact
        feet_air_time_raw = feet_air_time.clone()
        if self.cfg.feet_air_time_penalize_short_steps:
            # More Berkeley-like: too-short steps can go negative (punished).
            feet_air_time = torch.clamp(
                feet_air_time,
                max=self.cfg.feet_air_time_threshold_max - self.cfg.feet_air_time_threshold_min,
            )
        else:
            # Softer: too-short steps are simply not rewarded (clamped to 0).
            feet_air_time = torch.clamp(
                feet_air_time,
                min=0.0,
                max=self.cfg.feet_air_time_threshold_max - self.cfg.feet_air_time_threshold_min,
            )
        # Only apply stepping rewards when we actually command walking.
        commanded_walk = torch.norm(self._velocity_commands[:, :2], dim=1) > 0.1
        rew_feet_air_time = (
            torch.sum(feet_air_time, dim=1)
            * commanded_walk.float()
            * self.cfg.rew_feet_air_time_scale
        )

        # Feet slide penalty: penalize horizontal foot speed while the foot is in contact.
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        foot_contact = (
            torch.max(
                torch.norm(net_contact_forces[:, :, self._contact_foot_body_ids, :], dim=-1),
                dim=1,
            )[0]
            > self.cfg.contact_force_threshold
        )
        foot_planar_speed = torch.norm(self.robot.data.body_lin_vel_w[:, self._foot_body_ids, :2], dim=-1)
        pen_feet_slide = torch.sum(foot_planar_speed * foot_contact.float(), dim=1) * self.cfg.pen_feet_slide_scale

        # Undesired contact penalty: knees/hips/pelvis touching ground is discouraged.
        undesired_contact = (
            torch.max(
                torch.norm(net_contact_forces[:, :, self._undesired_contact_body_ids, :], dim=-1),
                dim=1,
            )[0]
            > self.cfg.contact_force_threshold
        )
        pen_undesired_contacts = (
            torch.sum(undesired_contact.float(), dim=1) * self.cfg.pen_undesired_contacts_scale
        )

        # Joint deviation penalty: keep selected "twist-prone" joints near their default pose.
        joint_deviation = torch.sum(
            torch.abs(
                self.robot.data.joint_pos[:, self._joint_deviation_ids]
                - self.robot.data.default_joint_pos[:, self._joint_deviation_ids]
            ),
            dim=1,
        )
        pen_joint_deviation = joint_deviation * self.cfg.pen_joint_deviation_scale

        # Joint acceleration penalty: discourages twitchy/high-frequency joint motion.
        joint_accel = torch.sum(self.robot.data.joint_acc[:, self._leg_joint_ids] ** 2, dim=1)
        pen_joint_accel = joint_accel * self.cfg.pen_joint_accel_scale

        # Flat orientation penalty: keep the base upright (projected gravity x/y near 0).
        projected_gravity = quat_apply_inverse(self.robot.data.root_quat_w, self._gravity_vec)
        flat_orientation = torch.sum(projected_gravity[:, :2] ** 2, dim=1)
        pen_flat_orientation = flat_orientation * self.cfg.pen_flat_orientation_scale

        self._update_diagnostics(
            base_lin_vel=base_lin_vel,
            first_contact=first_contact,
            last_air_time=last_air_time,
            feet_air_time_raw=feet_air_time_raw,
            foot_contact=foot_contact,
            foot_planar_speed=foot_planar_speed,
            undesired_contact=undesired_contact,
            flat_orientation=flat_orientation,
            joint_deviation=joint_deviation,
        )

        # Merge shaping terms into the reward dict so everything logs consistently.
        reward_terms.update(
            {
                "feet_air_time": rew_feet_air_time,
                "feet_slide": pen_feet_slide,
                "undesired_contacts": pen_undesired_contacts,
                "joint_deviation": pen_joint_deviation,
                "joint_accel": pen_joint_accel,
                "flat_orientation": pen_flat_orientation,
            }
        )
        if self.cfg.scale_reward_terms_by_dt:
            # Optional "per-second" scaling (more comparable across control rates).
            reward_terms = {key: value * self.step_dt for key, value in reward_terms.items()}

        # PPO expects one scalar reward per environment per step: sum all active terms.
        reward = torch.sum(torch.stack(list(reward_terms.values())), dim=0)
        reward_terms["total_reward"] = reward

        # Accumulate per-episode sums; emitted to TensorBoard on reset in `_reset_idx`.
        for key, value in reward_terms.items():
            self._episode_sums[key] += value

        return reward

    # ==================================================================
    # Reset
    # ==================================================================
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)

        if not hasattr(self, "_episode_sums"):
            return

        extras = {}
        for key, value in self._episode_sums.items():
            extras[f"Episode_Reward/{key}"] = torch.mean(value[env_ids]) / self.max_episode_length_s
            value[env_ids] = 0.0
        extras["Episode_Termination/fell_below_height"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        self._add_diagnostics_to_extras(env_ids, extras)

        self.extras["log"] = self.extras.get("log", {})
        self.extras["log"].update(extras)
