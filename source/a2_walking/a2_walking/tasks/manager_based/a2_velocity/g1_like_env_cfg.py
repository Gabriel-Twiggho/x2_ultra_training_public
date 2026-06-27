# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1-like training-logic variant for the manager-based A2 velocity task.

This keeps the A2 robot asset and actuator gains untouched, but changes the
task logic to more closely match Isaac Lab's successful G1 flat locomotion
configuration.
"""

from __future__ import annotations

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .flat_env_cfg import A2VelocityFlatEnvCfg


@configclass
class A2VelocityG1LikeEnvCfg(A2VelocityFlatEnvCfg):
    """A2 manager-based flat task with G1-like command/reward/termination logic."""

    def __post_init__(self):
        super().__post_init__()

        # Match the longer G1 flat episode horizon.
        self.episode_length_s = 20.0

        # Match G1's noisy proprioceptive training observations, limited to the
        # A2 leg-only observation set used by this experiment.
        self.observations.policy.enable_corruption = True
        self.observations.policy.base_lin_vel.noise = Unoise(n_min=-0.1, n_max=0.1)
        self.observations.policy.base_ang_vel.noise = Unoise(n_min=-0.2, n_max=0.2)
        self.observations.policy.projected_gravity.noise = Unoise(n_min=-0.05, n_max=0.05)
        self.observations.policy.joint_pos.noise = Unoise(n_min=-0.01, n_max=0.01)
        self.observations.policy.joint_vel.noise = Unoise(n_min=-1.5, n_max=1.5)

        # G1/H1 rely on torso contact termination, not a separate orientation kill.
        self.terminations.base_orientation = None

        # More forgiving early velocity reward and G1-like yaw tracking weight.
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.5

        # Match the G1 foot-slide pressure. This should make early exploration
        # less afraid of any stance-foot motion.
        self.rewards.feet_slide.weight = -0.1

        # Restore G1-style richer velocity commands: forward, lateral, and yaw.
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.resampling_time_range = (10.0, 10.0)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)

        # Restore the G1-style reset pose randomization. Reset velocities stay
        # zero so this remains gentler than the base rough-terrain task.
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }

        # G1 keeps this event active with fixed material values. This is not a
        # stiffness/PD change; it just gives the robot the same contact-material
        # assumption as the reference task.
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.8, 0.8),
                "dynamic_friction_range": (0.6, 0.6),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 64,
            },
        )


@configclass
class A2VelocityG1LikeEnvCfg_PLAY(A2VelocityG1LikeEnvCfg):
    """Small play/evaluation variant for the G1-like A2 task."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.5)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
