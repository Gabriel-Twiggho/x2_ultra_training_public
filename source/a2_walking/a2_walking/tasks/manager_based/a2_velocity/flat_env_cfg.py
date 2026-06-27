# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based flat velocity task for the AGIBOT A2/X2 humanoid.

This task is intentionally close to Isaac Lab's G1 flat locomotion task, but
keeps the first experiment narrow: flat ground, forward-only commands, no
pushes, no observation corruption, and leg-only position actions.

posture: straight / mild inward / collapsed
movement: stand / slow_shuffle / fast_shuffle / push_off / catch_attempt
stability: stable / falls_sometimes / falls_often
"""

from __future__ import annotations

from copy import deepcopy

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from a2_walking.robots.a2 import A2_CFG
from a2_walking.tasks.direct.a2_walking.a2_walking_env_cfg import A2_LEG_JOINT_NAMES


A2_MANAGER_CFG = deepcopy(A2_CFG).replace(prim_path="{ENV_REGEX_NS}/Robot")
A2_MANAGER_CFG.spawn.activate_contact_sensors = True
A2_MANAGER_CFG.soft_joint_pos_limit_factor = 1.0 #1.0 is no limit, 0.9 is limit


@configclass
class A2VelocityObservationsCfg:
    """Proprioceptive policy observations for the leg-only A2 task."""

    @configclass
    class PolicyCfg(ObsGroup):
        #base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=A2_LEG_JOINT_NAMES)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=A2_LEG_JOINT_NAMES)},
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class A2VelocityActionsCfg:
    """Leg-only joint-position actions.

    The PPO wrapper clips raw actions to [-1, 1]. These scales therefore define
    the maximum offset from the default pose. Hips/knees get enough range to
    discover swing, while ankles are deliberately less dominant than in the
    previous direct-policy run.

    old values,
    ".*_hip_pitch_joint": 0.5,
    ".*_knee_joint": 0.5,
    ".*_ankle_pitch_joint": 0.25,
    ".*_hip_yaw_joint": 0.25,
    """

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=A2_LEG_JOINT_NAMES,
        scale={
            ".*_hip_pitch_joint": 1.0,
            ".*_hip_roll_joint": 0.35,
            ".*_hip_yaw_joint": 0.5,
            ".*_knee_joint": 1.2,
            ".*_ankle_pitch_joint": 0.7,
            ".*_ankle_roll_joint": 0.25,
        },
        preserve_order=True,
        use_default_offset=True,
    )



@configclass
class A2VelocityRewardsCfg(RewardsCfg):

    #Large penalty when an episode ends early, so falling/contact failures are strongly discouraged.
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    #Reward matching the commanded x/y velocity in the robot's yaw-aligned frame.
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.35},
    )
    # Reward matching the commanded yaw rate, this is low because yaw is disabled for this flat run.
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=0.25,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    #Reward feet that spend enough time in the air before contact, encouraging real steps.
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=4.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
            "threshold": 0.5,
        },
    )
    # Penalize feet sliding across the ground while in contact.
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
        },
    )
    #Penalize ankle joints approaching their position limits.
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "left_ankle_pitch_joint",
                    "left_ankle_roll_joint",
                    "right_ankle_pitch_joint",
                    "right_ankle_roll_joint",
                ],
            )
        },
    )
    #Penalize hip yaw/roll joints drifting too far from the default standing pose.
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "left_hip_yaw_joint",
                    "left_hip_roll_joint",
                    "right_hip_yaw_joint",
                    "right_hip_roll_joint",
                ],
            )
        },
    )
    #Lightly penalize ankle roll deviation to avoid using ankle twist as a balance trick.
    joint_deviation_ankle_roll = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "left_ankle_roll_joint",
                    "right_ankle_roll_joint",
                ],
            )
        },
    )


@configclass
class A2VelocityTerminationsCfg:
    """Termination conditions for the flat A2 manager-based experiment."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    "pelvis",
                    "waist_yaw_link",
                    "waist_pitch_link",
                    "torso_link",
                    "left_shoulder_pitch_link",
                    "left_shoulder_roll_link",
                    "left_shoulder_yaw_link",
                    "left_elbow_link",
                    "left_wrist_yaw_link",
                    "left_wrist_pitch_link",
                    "left_wrist_roll_link",
                    "left_knee_link",
                    "left_hip_yaw_link",
                    "left_hip_roll_link",
                    "left_hip_pitch_link",
                    "right_shoulder_pitch_link",
                    "right_shoulder_roll_link",
                    "right_shoulder_yaw_link",
                    "right_elbow_link",
                    "right_wrist_yaw_link",
                    "right_wrist_pitch_link",
                    "right_wrist_roll_link",
                    "right_knee_link",
                    "right_hip_yaw_link",
                    "right_hip_roll_link",
                    "right_hip_pitch_link",
                    "head_yaw_link",
                    "head_pitch_link",
                ],
            ),
            "threshold": 1.0,
        },
    )
    base_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.9})


@configclass
class A2VelocityFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Flat-ground, forward-only manager-based A2 velocity task."""

    observations: A2VelocityObservationsCfg = A2VelocityObservationsCfg()
    actions: A2VelocityActionsCfg = A2VelocityActionsCfg()
    rewards: A2VelocityRewardsCfg = A2VelocityRewardsCfg()
    terminations: A2VelocityTerminationsCfg = A2VelocityTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # Scene
        self.scene.robot = A2_MANAGER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 4096
        self.scene.env_spacing = 4.0
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.curriculum.terrain_levels = None

        # Timing
        self.episode_length_s = 10.0
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation

        # Clean first experiment: no push, no added mass/COM randomization, no reset velocity.
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_base.params = {
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }

        # Forward-only commands for the first comparison run.
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (10.0, 10.0)
        self.commands.base_velocity.ranges.lin_vel_x = (0.15, 0.5)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        # Base reward terms inherited from Isaac Lab's velocity task.
        self.rewards.undesired_contacts = None
        self.rewards.lin_vel_z_l2.weight = -0.2
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.dof_acc_l2.weight = -1.0e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            joint_names=[
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_joint",
                "right_hip_pitch_joint",
                "right_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_knee_joint",
            ],
        )
        self.rewards.dof_torques_l2.weight = -1.5e-7
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=A2_LEG_JOINT_NAMES)
        self.terminations.base_orientation = None

@configclass
class A2VelocityFlatEnvCfg_PLAY(A2VelocityFlatEnvCfg):
    """Small deterministic play/evaluation variant."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.3, 0.3)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
