# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
THIS FILE IS BASICALLY: What world to create + what Robot to use + what RL inputs/outputs/reward scales are.

Configuration for the A2 walking task environment.

Observation space (45):
    - Base angular velocity in base frame      (3)
    - Projected gravity vector in base frame   (3)
    - Velocity command [vx, vy, yaw_rate]      (3)
    - Leg joint positions (12 joints)          (12)
    - Leg joint velocities (12 joints)         (12)
    - Previous actions                         (12)
                                         Total: 45

Action space (12):
    - Position offsets for the 12 leg joints.
      Policy outputs in [-1, 1], scaled by action_scale (radians)
      and added to the default standing joint positions.

The waist, head, and arms are NOT in the action space. They are held
at their default positions by the implicit PD actuators configured in
the ArticulationCfg. This is sufficient for "walk a couple steps".
"""


from __future__ import annotations

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from a2_walking.robots.a2 import A2_CFG


A2_LEG_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]


@configclass
class EventCfg:
    """Mild domain randomization for sim-to-real robustness.

    Set ``A2WalkingEnvCfg.events`` to ``None`` to disable all of this for a
    cleaner baseline run. Individual terms can also be set to ``None``.
    """

    # Randomize foot/link contact friction once per environment at startup.
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.2),
            "dynamic_friction_range": (0.7, 1.1),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    # Slightly vary link masses and inertia. Keep this conservative while the
    # walking policy is still young, then widen later if transfer needs it.
    body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    # Vary the implicit PD gains on only the leg joints that the policy drives.
    leg_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=A2_LEG_JOINT_NAMES),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # Useful later, but leave it off for the first long training run:
    # push_robot = EventTerm(
    #     func=mdp.push_by_setting_velocity,
    #     mode="interval",
    #     interval_range_s=(8.0, 12.0),
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot"),
    #         "velocity_range": {"x": (-0.15, 0.15), "y": (-0.10, 0.10)},
    #     },
    # )


@configclass
class A2WalkingEnvCfg(DirectRLEnvCfg):                                      #Belongs to direct workflow RL env
                                                                            #will create object of this class in cfg file
    # ── Environment ──────────────────────────────────────────────────
    episode_length_s = 10.0      # seconds per episode
    decimation = 4               # policy at 120/4 = 30 Hz
    action_scale = 0.25          # [-1,1] -> ±0.25 rad offset from default
    reset_joint_noise_scale = 0.0 # radians of reset pose noise; keep 0 while learning the first gait
    action_space = 12            # 12 leg joints
    observation_space = 45       # see docstring above
    state_space = 0              # no asymmetric critic

    # ── Simulation ───────────────────────────────────────────────────
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,             # 120 Hz physics
        render_interval=decimation,
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # ── Scene ────────────────────────────────────────────────────────
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=4.0,            #4M spacing
        replicate_physics=True,     #makes physics same across all robots
        clone_in_fabric=False,        #improves performance if true, it enables cloneing of envs in fabric
        #num_envs=1,
        #env_spacing=4.0,
        #replicate_physics=False,
       #clone_in_fabric=False,
    )

    # Set this to None to run without domain randomization.
    events: EventCfg | None = EventCfg()
    #events: EventCfg | None = None #to run without domain randomization


    # ── Robot ────────────────────────────────────────────────────────
    robot = A2_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # ── Leg joint names (action space) ───────────────────────────────
    leg_joint_names: list = A2_LEG_JOINT_NAMES

    # ── Velocity command ranges ──────────────────────────────────────
    # Each episode, a random velocity command is sampled from these ranges.
    # Start with forward-only walking; add lateral/turning later.
    lin_vel_x_range: tuple = (0.15, 0.5)    # forward speed (m/s)
    lin_vel_y_range: tuple = (0.0, 0.0)    # lateral (disabled)
    ang_vel_z_range: tuple = (0.0, 0.0)    # yaw rate (disabled)
    # So training objective right now is: walk forward at random speeds up to 0.5m/s

    # ── Reward scales ────────────────────────────────────────────────
    # Positive = reward, Negative = penalty.
    # Tune these based on tensorboard curves during training.
    rew_lin_vel_xy_scale: float = 2.0       # track commanded forward velocity
    rew_ang_vel_z_scale: float = 0.5        # track commanded yaw rate
    pen_lin_vel_z_scale: float = -2.0       # penalize vertical body bouncing
    pen_ang_vel_xy_scale: float = -0.05     # penalize body roll/pitch rotation
    pen_joint_torque_scale: float = -0.0001 # penalize large torques (energy)
    pen_joint_accel_scale: float = -2.5e-7  # penalize jerky joint accelerations, not actually used in a2_walking_env_cfg.py
    pen_action_rate_scale: float = -0.01    # penalize large action changes
    pen_stall_scale: float = -1.0           # penalize standing still when commanded to walk
    rew_alive_scale: float = 0.1            # bonus for not falling
    #rew_feet_air_time_scale
    #pen_undesired_contacts_scale
    #pen_joint_accel_scale


    # ── Termination ──────────────────────────────────────────────────
    # If the root link (pelvis/base) drops below this height, the episode
    # ends early with a death penalty. Set this to roughly half the
    # standing height of your A2.
    termination_height: float = 0.5
