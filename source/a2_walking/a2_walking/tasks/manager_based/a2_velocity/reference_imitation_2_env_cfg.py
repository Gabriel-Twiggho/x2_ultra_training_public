# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-2 locomotion fine-tune after reference imitation.

This task is meant to resume from ``A2-Reference-Imitation-Manager-v0``.
To keep that checkpoint loadable, it intentionally keeps the same full-body
action space and policy observation layout. The reference observations remain
available as a gait-clock/context input, but the reference tracking rewards are
removed so PPO can optimize commanded walking, turning, posture, and robustness.
"""

from __future__ import annotations

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .reference_imitation_env_cfg import (
    A2_FULL_BODY_JOINT_NAMES,
    A2ReferenceImitationEnvCfg,
)


@configclass
class A2ReferenceImitation2EnvCfg(A2ReferenceImitationEnvCfg):
    """Commanded locomotion fine-tune using the imitation policy as a warm start."""

    def __post_init__(self):
        super().__post_init__()

        # Longer horizon like the G1 locomotion configs. The reference phase
        # still wraps in the observations, but it is no longer directly rewarded.
        self.episode_length_s = 20.0

        # Keep the observation dimensions identical to the imitation task, but
        # add mild proprioceptive noise for robustness.
        self.observations.policy.enable_corruption = True
        self.observations.policy.base_ang_vel.noise = Unoise(n_min=-0.15, n_max=0.15)
        self.observations.policy.projected_gravity.noise = Unoise(n_min=-0.04, n_max=0.04)
        self.observations.policy.joint_pos.noise = Unoise(n_min=-0.01, n_max=0.01)
        self.observations.policy.joint_vel.noise = Unoise(n_min=-1.0, n_max=1.0)

        # No more reference imitation reward in stage 2. The policy can still
        # use reference phase/context observations because changing obs shape
        # would make the stage-1 checkpoint incompatible.
        self.rewards.reference_joint_pos = None
        self.rewards.reference_joint_vel = None
        self.rewards.reference_knee_pos = None
        self.rewards.reference_knee_vel = None
        self.rewards.reference_arm_pos = None
        self.rewards.reference_arm_vel = None
        self.rewards.contralateral_arm_swing = None
        self.rewards.biped_anti_phase_contact = None

        # Commanded locomotion is now the main task. Start with forward + yaw
        # turns; avoid lateral walking until straight/yaw control is reliable.
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        self.commands.base_velocity.ranges.lin_vel_x = (0.15, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)

        # G1-like reward pressure, but gentler than a from-scratch task so we
        # do not immediately erase the gait learned from imitation.
        self.rewards.track_lin_vel_xy_exp.weight = 2.5
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.5
        self.rewards.feet_air_time.weight = 0.75
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.feet_slide.weight = -0.1
        self.rewards.lin_vel_z_l2.weight = -0.2
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.action_rate_l2.weight = -0.006
        self.rewards.dof_acc_l2.weight = -1.0e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES)
        self.rewards.dof_torques_l2.weight = -1.5e-7
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=A2_FULL_BODY_JOINT_NAMES
        )
        self.rewards.joint_deviation_hip.weight = -0.1
        self.rewards.joint_deviation_ankle_roll.weight = -0.05

        # Once imitation rewards are gone, upper body needs a simple posture
        # prior. This prevents arms/wrists/head from becoming free reward hacks.
        self.rewards.joint_deviation_upper_body = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        "waist_yaw_joint",
                        "waist_pitch_joint",
                        "waist_roll_joint",
                        "head_yaw_joint",
                        "head_pitch_joint",
                        "left_shoulder_pitch_joint",
                        "left_shoulder_roll_joint",
                        "left_shoulder_yaw_joint",
                        "left_elbow_joint",
                        "left_wrist_yaw_joint",
                        "left_wrist_pitch_joint",
                        "left_wrist_roll_joint",
                        "right_shoulder_pitch_joint",
                        "right_shoulder_roll_joint",
                        "right_shoulder_yaw_joint",
                        "right_elbow_joint",
                        "right_wrist_yaw_joint",
                        "right_wrist_pitch_joint",
                        "right_wrist_roll_joint",
                    ],
                )
            },
        )

        # Mild domain randomization. Keep mass/COM randomization off for now;
        # this is a fine-tune stage, not the final hardening curriculum.
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.7, 1.1),
                "dynamic_friction_range": (0.5, 0.9),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 64,
            },
        )
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8.0, 12.0),
            params={
                "velocity_range": {
                    "x": (-0.2, 0.2),
                    "y": (-0.2, 0.2),
                    "yaw": (-0.25, 0.25),
                }
            },
        )
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.25, 0.25), "y": (-0.25, 0.25), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }


@configclass
class A2ReferenceImitation2EnvCfg_PLAY(A2ReferenceImitation2EnvCfg):
    """Small deterministic play/evaluation variant for stage-2 fine-tuning."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
        self.events.push_robot = None
        self.events.reset_robot_joints.params["randomize_phase"] = False
        self.commands.base_velocity.ranges.lin_vel_x = (0.8, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
