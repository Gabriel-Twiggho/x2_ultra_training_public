# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reference-imitation manager task for real X2 walking data."""

from __future__ import annotations

import os
from pathlib import Path

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from a2_walking.tasks.direct.a2_walking.a2_walking_env_cfg import A2_LEG_JOINT_NAMES

from . import mdp as ref_mdp
from .flat_env_cfg import A2VelocityFlatEnvCfg


A2_FULL_BODY_JOINT_NAMES = [
    *A2_LEG_JOINT_NAMES,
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
]
A2_FULL_BODY_REFERENCE_WEIGHTS = [
    *([1.0] * len(A2_LEG_JOINT_NAMES)),
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
    0.3,
]
A2_LEFT_LEG_SHAPE_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
]
A2_RIGHT_LEG_SHAPE_JOINT_NAMES = [
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
]
A2_LEG_SHAPE_REFERENCE_WEIGHTS = [1.0, 2.0, 1.0]

REPO_ROOT = Path(__file__).resolve().parents[6]
DEFAULT_REFERENCE_DIR = REPO_ROOT / "reference_data" / "x2_walk_reference"
REFERENCE_DIR = Path(os.environ.get("X2_ULTRA_REFERENCE_DIR", str(DEFAULT_REFERENCE_DIR))).expanduser()
# These values are clip-specific. For each newly converted bag, choose a
# sustained walking window from base_footprint.csv/playback and update these
# together with the defaults documented in mdp/reference_motion.py.
REFERENCE_START_FRAME = 200
REFERENCE_END_FRAME = 400
REFERENCE_RATE_HZ = 50.0
REFERENCE_FORWARD_VEL = 0.67

REFERENCE_PARAMS = {
    "reference_dir": str(REFERENCE_DIR),
    "reference_kind": "full",
    "start_frame": REFERENCE_START_FRAME,
    "end_frame": REFERENCE_END_FRAME,
    "rate_hz": REFERENCE_RATE_HZ,
    "joint_names": A2_FULL_BODY_JOINT_NAMES,
}
LEFT_LEG_SHAPE_REFERENCE_PARAMS = {**REFERENCE_PARAMS, "joint_names": A2_LEFT_LEG_SHAPE_JOINT_NAMES}
RIGHT_LEG_SHAPE_REFERENCE_PARAMS = {**REFERENCE_PARAMS, "joint_names": A2_RIGHT_LEG_SHAPE_JOINT_NAMES}


@configclass
class A2ReferenceImitationActionsCfg:
    """Full-body joint-position actions for reference imitation."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=A2_FULL_BODY_JOINT_NAMES,
        scale={
            ".*_hip_pitch_joint": 1.0,
            ".*_hip_roll_joint": 0.35,
            ".*_hip_yaw_joint": 0.5,
            ".*_knee_joint": 1.2,
            ".*_ankle_pitch_joint": 0.7,
            ".*_ankle_roll_joint": 0.35,
            ".*waist_yaw_joint": 0.35,
            ".*waist_pitch_joint": 0.2,
            ".*waist_roll_joint": 0.3,
            ".*head_yaw_joint": 0.15,
            ".*head_pitch_joint": 0.15,
            ".*shoulder_pitch_joint": 1.0,
            ".*shoulder_roll_joint": 0.6,
            ".*shoulder_yaw_joint": 0.9,
            ".*elbow_joint": 1.4,
            ".*wrist_yaw_joint": 0.2,
            ".*wrist_pitch_joint": 0.5,
            ".*wrist_roll_joint": 0.2,
        },
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class A2ReferenceImitationObservationsCfg:
    """Policy observations for phase-aware reference imitation."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES)},
        )
        actions = ObsTerm(func=mdp.last_action)
        reference_phase = ObsTerm(func=ref_mdp.reference_phase, params=REFERENCE_PARAMS)
        reference_joint_pos = ObsTerm(
            func=ref_mdp.reference_joint_pos_rel,
            params={**REFERENCE_PARAMS, "asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES)},
        )
        reference_joint_vel = ObsTerm(func=ref_mdp.reference_joint_vel, params=REFERENCE_PARAMS)
        reference_velocity = ObsTerm(func=ref_mdp.reference_base_velocity, params=REFERENCE_PARAMS)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class A2ReferenceImitationEnvCfg(A2VelocityFlatEnvCfg):
    """Flat-ground velocity task with soft tracking of a real X2 walking clip."""

    actions: A2ReferenceImitationActionsCfg = A2ReferenceImitationActionsCfg()
    observations: A2ReferenceImitationObservationsCfg = A2ReferenceImitationObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # The reference window is shorter than this and wraps by phase. A 10 s
        # episode lets PPO see more than one gait cycle while still resetting
        # often enough to recover from bad early policies.
        self.episode_length_s = 10

        self.events.reset_robot_joints = EventTerm(
            func=ref_mdp.reset_to_reference,
            mode="reset",
            params={
                **REFERENCE_PARAMS,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES),
                "randomize_phase": True,
                "root_lin_vel_x": REFERENCE_FORWARD_VEL,
            },
        )

        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (10.0, 10.0)
        self.commands.base_velocity.ranges.lin_vel_x = (REFERENCE_FORWARD_VEL, REFERENCE_FORWARD_VEL)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        self.rewards.termination_penalty.weight = -200.0
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.45
        self.rewards.track_ang_vel_z_exp.weight = 0.25
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.5
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.feet_slide.weight = -0.1
        self.rewards.joint_deviation_hip.weight = -0.2
        self.rewards.joint_deviation_ankle_roll.weight = -0.1
        self.rewards.reference_joint_pos = RewTerm(
            func=ref_mdp.track_reference_joint_pos_exp,
            weight=3.0,
            params={
                **REFERENCE_PARAMS,
                "std": 0.35,
                "joint_weights": A2_FULL_BODY_REFERENCE_WEIGHTS,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES),
            },
        )
        self.rewards.reference_joint_vel = RewTerm(
            func=ref_mdp.track_reference_joint_vel_exp,
            weight=0.75,
            params={
                **REFERENCE_PARAMS,
                "std": 6.0,
                "joint_weights": A2_FULL_BODY_REFERENCE_WEIGHTS,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_FULL_BODY_JOINT_NAMES),
            },
        )
        self.rewards.reference_left_leg_shape_pos = RewTerm(
            func=ref_mdp.track_reference_joint_pos_exp,
            weight=1.0,
            params={
                **LEFT_LEG_SHAPE_REFERENCE_PARAMS,
                "std": 0.25,
                "joint_weights": A2_LEG_SHAPE_REFERENCE_WEIGHTS,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_LEFT_LEG_SHAPE_JOINT_NAMES),
            },
        )
        self.rewards.reference_right_leg_shape_pos = RewTerm(
            func=ref_mdp.track_reference_joint_pos_exp,
            weight=1.0,
            params={
                **RIGHT_LEG_SHAPE_REFERENCE_PARAMS,
                "std": 0.25,
                "joint_weights": A2_LEG_SHAPE_REFERENCE_WEIGHTS,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_RIGHT_LEG_SHAPE_JOINT_NAMES),
            },
        )
        self.rewards.reference_left_leg_shape_vel = RewTerm(
            func=ref_mdp.track_reference_joint_vel_exp,
            weight=0.35,
            params={
                **LEFT_LEG_SHAPE_REFERENCE_PARAMS,
                "std": 4.0,
                "joint_weights": A2_LEG_SHAPE_REFERENCE_WEIGHTS,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_LEFT_LEG_SHAPE_JOINT_NAMES),
            },
        )
        self.rewards.reference_right_leg_shape_vel = RewTerm(
            func=ref_mdp.track_reference_joint_vel_exp,
            weight=0.35,
            params={
                **RIGHT_LEG_SHAPE_REFERENCE_PARAMS,
                "std": 4.0,
                "joint_weights": A2_LEG_SHAPE_REFERENCE_WEIGHTS,
                "asset_cfg": SceneEntityCfg("robot", joint_names=A2_RIGHT_LEG_SHAPE_JOINT_NAMES),
            },
        )

        self.terminations.base_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


@configclass
class A2ReferenceImitationEnvCfg_PLAY(A2ReferenceImitationEnvCfg):
    """Small deterministic play/evaluation variant for reference imitation."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 20.0
        self.events.physics_material = None
        self.events.reset_robot_joints.params["randomize_phase"] = False
