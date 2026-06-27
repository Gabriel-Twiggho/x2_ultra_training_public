"""ArticulationCfg for the AGIBOT A2 humanoid robot.

This file describes the robot asset, not the full RL environment. It tells
Isaac Lab:
    - which USD file to spawn,
    - which rigid-body/articulation physics limits to apply,
    - what pose the robot resets into,
    - which actuator model controls each joint group.

The surrounding task environment, such as timestep, terrain, number of
parallel envs, action space, observations, and rewards, lives in
``tasks/direct/a2_walking/a2_walking_env_cfg.py``.

Actuator note:
    A2 is configured with implicit actuators below. In Isaac Lab this means
    PhysX applies the PD drive inside the physics solve. Each joint group is
    represented by an ``ImplicitActuatorCfg`` object that maps joint names to
    stiffness and damping gains.

IMPORTANT: Before using this file, set ``X2_ULTRA_USD_PATH`` to the USD
asset you converted from your own URDF/robot description. Robot assets are not
included in this public repo.

The stiffness and damping values below are starting points based on Phase 6
gain tuning. Replace them with your actual tuned values from the
Stiffness_Damping.xlsx spreadsheet.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg


A2_USD_PATH = os.environ.get("X2_ULTRA_USD_PATH", "/path/to/X2Ultra_Isaaclab.usd")


A2_CFG = ArticulationCfg(
    # Robot spawn configuration. The USD defines the links, joints, meshes,
    # and collision geometry; these nested physics configs override important
    # simulation limits and solver settings for the spawned articulation.
    spawn=sim_utils.UsdFileCfg(                                     #load robot from USD path
        usd_path=A2_USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,                             #simulation safety caps not joint limits
            max_angular_velocity=1000.0,                            #if observing explostions thenn can lower
            max_depenetration_velocity=100.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,                          #reduced instability for now but may want to change later
            solver_position_iteration_count=8,                      #physics solver iteration counts, if bottleneck then can lower
            solver_velocity_iteration_count=4,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(                     #This is the robots reset Pose
        # Standing height — measure from ground to root link in Isaac Sim.
        # 0.95m is an estimate; adjust if the robot spawns floating or clipping.
        #pos=(0.0, 0.0, 0.8),
        #pos=(0.0, 0.0, 0.95),
        #pos=(0.0, 0.0, 0.8),
        pos=(0.0, 0.0, 0.85),
        joint_pos={
            # Legs — neutral standing (all zeros may not be "standing" for your
            # URDF; check the default pose in Isaac Sim and adjust if needed)
            "left_hip_pitch_joint": -0.3121,
            "left_hip_roll_joint": -0.0786,
            "left_hip_yaw_joint": 0.0092,
            "left_knee_joint": 0.5525,
            "left_ankle_pitch_joint": -0.3072,
            "left_ankle_roll_joint": 0.1114,
            "right_hip_pitch_joint": -0.2582,
            "right_hip_roll_joint": 0.0292,
            "right_hip_yaw_joint": 0.0044,
            "right_knee_joint": 0.4752,
            "right_ankle_pitch_joint": -0.2843,
            "right_ankle_roll_joint": 0.0053,
            # Waist — locked upright
            "waist_yaw_joint": 0.0143,
            "waist_pitch_joint": -0.0227,
            "waist_roll_joint": 0.0177,
            # Head — neutral
            "head_yaw_joint": -0.0001,
            "head_pitch_joint": 0.0157,
            # Left arm — neutral hanging
            "left_shoulder_pitch_joint": 0.3964,
            "left_shoulder_roll_joint": -0.0113,
            "left_shoulder_yaw_joint": -0.0101,
            "left_elbow_joint": -1.168,
            "left_wrist_yaw_joint": 0.0041,
            "left_wrist_pitch_joint": 0.0151,
            "left_wrist_roll_joint": -0.002,
            # Right arm — neutral hanging
            "right_shoulder_pitch_joint": 0.3951,
            "right_shoulder_roll_joint": 0.0131,
            "right_shoulder_yaw_joint": 0.0138,
            "right_elbow_joint": -1.1667,
            "right_wrist_yaw_joint": -0.003,
            "right_wrist_pitch_joint": 0.0158,
            "right_wrist_roll_joint": 0.0014,
        },
    ),
    # Actuator model for the robot.
    #
    # All groups use ImplicitActuatorCfg, so the robot is currently configured
    # as an implicit/PhysX-PD articulation. The RL policy sends position targets
    # only for the leg joints; waist, head, and arms are still actuator objects,
    # but they simply hold their default reset positions.
    actuators={
        # ── Legs (12 joints) — trained by the RL policy ──
        # These are implicit (PhysX PD) actuators. The policy sends position
        # targets; PhysX applies PD control at the physics substep rate.
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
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
            ],
            # Stiffness (kp) and damping (kd) — from Phase 6 tuning.
            # Replace with your actual values from Stiffness_Damping.xlsx.
            stiffness={
                ".*hip_pitch.*": 600.0,
                ".*hip_roll.*": 450.0,
                ".*hip_yaw.*": 450.0,
                ".*knee.*": 400.0,
                ".*ankle_pitch.*": 200.0,
                ".*ankle_roll.*": 200.0,
            },
            damping={
                ".*hip_pitch.*": 5.0,
                ".*hip_roll.*": 5.0,
                ".*hip_yaw.*": 5.0,
                ".*knee.*": 5.0,
                ".*ankle_pitch.*": 2.0,
                ".*ankle_roll.*": 2.0,
            },
            effort_limit_sim={
                ".*hip_pitch.*": 120.0,
                ".*hip_roll.*": 120.0,
                ".*hip_yaw.*": 60.0,
                ".*knee.*": 120.0,
                ".*ankle_pitch.*": 80.0,
                ".*ankle_roll.*": 40.0,
            }
        ),
        # ── Waist (3 joints) — NOT trained, held stiff passively ──
        # High stiffness keeps the torso upright without the policy controlling it.
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
                "waist_pitch_joint",
                "waist_roll_joint",
            ],
            stiffness={
                ".*waist_yaw_joint.*": 500.0,
                ".*waist_pitch_joint.*": 500.0,
                ".*waist_roll_joint.*": 500.0,
            },
            damping={
                ".*waist_yaw_joint.*": 10.0,
                ".*waist_pitch_joint.*": 10.0,
                ".*waist_roll_joint.*": 10.0,
            },
        ),
        # ── Head (2 joints) — NOT trained, held still ──
        "head": ImplicitActuatorCfg(
            joint_names_expr=[
                "head_yaw_joint",
                "head_pitch_joint",
            ],
            stiffness={
                ".*head_yaw_joint.*": 6.4,
                ".*head_pitch_joint.*": 10.0,
            },
            damping={
                ".*head_yaw_joint.*": 0.228,
                ".*head_pitch_joint.*": 0.8,
            },
        ),
        # ── Arms (14 joints) — NOT trained, held in place passively ──
        # The PD controller holds them at default_joint_pos. They won't flop
        # around but they also won't swing for balance. This is fine for
        # "walk a couple steps". To add arm swing later, move these joints
        # into the action space.
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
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
            stiffness={
                ".*shoulder_pitch_joint.*": 300.0,
                ".*shoulder_roll.*": 300.0,
                ".*shoulder_yaw.*": 300.0,
                ".*elbow.*": 200.0,
                ".*wrist.*": 80.0,
            },
            damping={
               # ".*shoulder_pitch_joint.*": 8.0,
               # ".*shoulder_roll.*": 2.0,
               # ".*shoulder_yaw.*": 2.0,
               # ".*elbow.*": 2.0,
               # ".*wrist.*": 2.0,
                ".*shoulder_pitch_joint.*": 5.0,
                ".*shoulder_roll.*": 5.0,
                ".*shoulder_yaw.*": 5.0,
                ".*elbow.*": 3.0,
                ".*wrist.*": 4.0,
            },
        ),
    },
)
"""Configuration for the AGIBOT A2 humanoid robot."""
