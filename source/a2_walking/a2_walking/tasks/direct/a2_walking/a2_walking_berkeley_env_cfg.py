# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Berkeley-inspired variant of the direct A2 walking task.

This config keeps the baseline A2 observation/action interface unchanged, but
adds contact sensing for reward terms that discourage foot twisting and
encourage real stepping.
"""

from __future__ import annotations

from copy import deepcopy

from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from a2_walking.robots.a2 import A2_CFG

from .a2_walking_env_cfg import A2WalkingEnvCfg


A2_BERKELEY_CFG = deepcopy(A2_CFG).replace(prim_path="/World/envs/env_.*/Robot")
A2_BERKELEY_CFG.spawn.activate_contact_sensors = True


@configclass
class A2WalkingBerkeleyEnvCfg(A2WalkingEnvCfg):
    """Direct A2 task plus Berkeley-style contact rewards."""

    # Enable contact reporting on the robot bodies. Observations stay at 45D;
    # this sensor is used only by the reward function.
    robot = A2_BERKELEY_CFG
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=1 / 120,
        track_air_time=True,
    )

    # Body groups used by the contact rewards. The foot bodies are the final
    # ankle roll links in the X2/A2 URDF, so they are the bodies we want in
    # intentional contact with the ground.
    foot_body_names: list[str] = [
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    ]
    undesired_contact_body_names: list[str] = [
        "pelvis",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "left_knee_link",
        "left_ankle_pitch_link",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "right_knee_link",
        "right_ankle_pitch_link",
    ]

    # Joints that tend to become "balance tricks" if the reward does not care
    # about clean leg posture.
    joint_deviation_names: list[str] = [
        "left_hip_yaw_joint",
        "left_ankle_roll_joint",
        "right_hip_yaw_joint",
        "right_ankle_roll_joint",
    ]

    # Berkeley-inspired contact reward scales.
    rew_feet_air_time_scale: float = 1.0
    pen_feet_slide_scale: float = -0.25
    pen_undesired_contacts_scale: float = -1.0
    pen_joint_deviation_scale: float = -0.05
    pen_flat_orientation_scale: float = 0.0

    # Direct env had this scale already, but the baseline reward function did
    # not use it. The Berkeley variant uses it to soften twitchy foot motions.
    pen_joint_accel_scale: float = -2.5e-7

    contact_force_threshold: float = 1.0
    feet_air_time_threshold_min: float = 0.2
    feet_air_time_threshold_max: float = 0.5
    feet_air_time_penalize_short_steps: bool = False
    scale_reward_terms_by_dt: bool = False


@configclass
class A2WalkingBerkeleyV1EnvCfg(A2WalkingBerkeleyEnvCfg):
    """More faithful Berkeley-style reward timing and posture shaping."""

    # Berkeley's RewardManager multiplies each active term by env step_dt.
    scale_reward_terms_by_dt: bool = True

    # Berkeley lets short air-time events become negative before applying the
    # upper clamp, so too-small steps are discouraged instead of ignored.
    feet_air_time_penalize_short_steps: bool = True

    # Berkeley flat config uses -5.0. We use the flat value because this direct
    # A2 task still trains on a plane.
    pen_flat_orientation_scale: float = -5.0
