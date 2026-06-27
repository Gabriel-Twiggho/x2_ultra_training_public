# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Straight-walking polish stage after reference imitation.

This task is meant to resume from a good mid-run checkpoint of
``A2-Reference-Imitation-Manager-v0``. It keeps the same full-body action and
observation layout, but changes the rewards to consolidate one straight,
alternating gait before the broader stage-2 command/randomization fine-tune.
"""

from __future__ import annotations

import os
from pathlib import Path

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from a2_walking.tasks.direct.a2_walking.a2_walking_env_cfg import A2_LEG_JOINT_NAMES

from . import mdp as ref_mdp
from .reference_imitation_env_cfg import (
    A2_FULL_BODY_JOINT_NAMES,
    A2ReferenceImitationEnvCfg,
)


REPO_ROOT = Path(__file__).resolve().parents[6]
DEFAULT_POLISH_REFERENCE_DIR = REPO_ROOT / "reference_data" / "x2_polish_reference"
REFERENCE_DIR = Path(
    os.environ.get(
        "X2_ULTRA_POLISH_REFERENCE_DIR",
        os.environ.get("X2_ULTRA_REFERENCE_DIR", str(DEFAULT_POLISH_REFERENCE_DIR)),
    )
).expanduser()
# Edit these constants when switching polish clips.
REFERENCE_START_FRAME = 150
REFERENCE_END_FRAME = 450
REFERENCE_RATE_HZ = 50.0
REFERENCE_FORWARD_VEL = 0.6

POLISH_FULL_REFERENCE_PARAMS = {
    "reference_dir": str(REFERENCE_DIR),
    "reference_kind": "full",
    "start_frame": REFERENCE_START_FRAME,
    "end_frame": REFERENCE_END_FRAME,
    "rate_hz": REFERENCE_RATE_HZ,
    "joint_names": A2_FULL_BODY_JOINT_NAMES,
}
POLISH_LEG_REFERENCE_PARAMS = {
    "reference_dir": str(REFERENCE_DIR),
    "reference_kind": "leg",
    "start_frame": REFERENCE_START_FRAME,
    "end_frame": REFERENCE_END_FRAME,
    "rate_hz": REFERENCE_RATE_HZ,
    "joint_names": A2_LEG_JOINT_NAMES,
}
POLISH_KNEE_JOINT_NAMES = ["left_knee_joint", "right_knee_joint"]
POLISH_KNEE_REFERENCE_PARAMS = {
    "reference_dir": str(REFERENCE_DIR),
    "reference_kind": "leg",
    "start_frame": REFERENCE_START_FRAME,
    "end_frame": REFERENCE_END_FRAME,
    "rate_hz": REFERENCE_RATE_HZ,
    "joint_names": POLISH_KNEE_JOINT_NAMES,
}

UPPER_BODY_POSTURE_JOINTS = [
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "head_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
]


@configclass
class A2ReferenceStraightPolishEnvCfg(A2ReferenceImitationEnvCfg):
    """Straight-gait consolidation after phase-1 reference imitation."""

    def __post_init__(self):
        super().__post_init__()

        # The base imitation task can add profile-specific optional arm-copy
        # rewards. Polish owns its own upper-body behavior, so clear any
        # inherited source-profile extras before defining polish rewards.
        self.rewards.reference_arm_pos = None
        self.rewards.reference_arm_vel = None

        # Keep checkpoint-compatible reference observations, but point them at
        # this polish clip/window instead of the base imitation module constants.
        self.observations.policy.reference_phase.params = POLISH_FULL_REFERENCE_PARAMS
        self.observations.policy.reference_joint_pos.params = {
            **POLISH_FULL_REFERENCE_PARAMS,
            "asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES),
        }
        self.observations.policy.reference_joint_vel.params = POLISH_FULL_REFERENCE_PARAMS
        self.observations.policy.reference_velocity.params = POLISH_FULL_REFERENCE_PARAMS

        # A single clean gait window should repeat cleanly. Disable random phase
        # for v1 so the first polish experiments are easy to interpret.
        self.episode_length_s = (REFERENCE_END_FRAME - REFERENCE_START_FRAME) / REFERENCE_RATE_HZ
        self.events.reset_robot_joints.params = {
            **POLISH_FULL_REFERENCE_PARAMS,
            "asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES),
            "randomize_phase": False,
            "root_lin_vel_x": REFERENCE_FORWARD_VEL,
        }

        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.resampling_time_range = (10.0, 10.0)
        self.commands.base_velocity.ranges.lin_vel_x = (REFERENCE_FORWARD_VEL, REFERENCE_FORWARD_VEL)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        # Consolidate the walking pattern: track legs, but stop copying recorded
        # upper body motion and reduce posture penalties that fight the gait.
        self.rewards.reference_joint_pos = RewTerm(
            func=ref_mdp.track_reference_joint_pos_exp,
            weight=4.0,
            params={
                **POLISH_LEG_REFERENCE_PARAMS,
                "std": 0.25,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_LEG_JOINT_NAMES),
            },
        )
        self.rewards.reference_joint_vel = RewTerm(
            func=ref_mdp.track_reference_joint_vel_exp,
            weight=1.25,
            params={
                **POLISH_LEG_REFERENCE_PARAMS,
                "std": 3.5,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_LEG_JOINT_NAMES),
            },
        )
        # The broad 12-joint leg reward can be satisfied by hip/ankle motion
        # while knees slowly stiffen. Keep a separate knee target so polish
        # preserves the walking flex/extend pattern found by imitation.
        self.rewards.reference_knee_pos = RewTerm(
            func=ref_mdp.track_reference_joint_pos_exp,
            weight=1.5,
            params={
                **POLISH_KNEE_REFERENCE_PARAMS,
                "std": 0.20,
                "asset_cfg": SceneEntityCfg("robot", joint_names=POLISH_KNEE_JOINT_NAMES),
            },
        )
        self.rewards.reference_knee_vel = RewTerm(
            func=ref_mdp.track_reference_joint_vel_exp,
            weight=0.75,
            params={
                **POLISH_KNEE_REFERENCE_PARAMS,
                "std": 2.8,
                "asset_cfg": SceneEntityCfg("robot", joint_names=POLISH_KNEE_JOINT_NAMES),
            },
        )

        self.rewards.track_lin_vel_xy_exp.weight = 2.5
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.45
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.4
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.feet_slide.weight = -0.1
        self.rewards.joint_deviation_hip.weight = -0.05
        self.rewards.joint_deviation_ankle_roll.weight = -0.02
        self.rewards.action_rate_l2.weight = -0.003
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES)
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=A2_FULL_BODY_JOINT_NAMES
        )

        self.rewards.biped_anti_phase_contact = RewTerm(
            func=ref_mdp.biped_anti_phase_contact_exp,
            weight=0.75,
            params={
                "std": 0.1,
                "max_err": 0.25,
                "velocity_threshold": 0.2,
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
                ),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        self.rewards.contralateral_arm_swing = RewTerm(
            func=ref_mdp.contralateral_shoulder_pitch_reference_exp,
            weight=0.2,
            params={
                **POLISH_LEG_REFERENCE_PARAMS,
                "std": 0.2,
                "amplitude": 0.12,
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
                ),
            },
        )
        self.rewards.joint_deviation_upper_body = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.08,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_POSTURE_JOINTS)},
        )


@configclass
class A2ReferenceStraightPolishEnvCfg_PLAY(A2ReferenceStraightPolishEnvCfg):
    """Small deterministic play/evaluation variant for straight-gait polish."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 20.0
        self.events.physics_material = None
        self.events.reset_robot_joints.params["randomize_phase"] = False
        self.commands.base_velocity.ranges.lin_vel_x = (REFERENCE_FORWARD_VEL, REFERENCE_FORWARD_VEL)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
