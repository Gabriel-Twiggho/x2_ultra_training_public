"""Full-body stand probe for the X2/A2 IsaacLab model.

This is a no-policy diagnostic. It applies full-body PD position targets
directly to the robot so we can answer one question before debugging walking:

    Can this USD + actuator setup hold any known standing pose?

Run from the project root:

    <ISAACLAB_DIR>/isaaclab.sh -p scripts/debug/x2_stand_probe.py \
        --pose recorded --real_time --disable_fabric
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_DIR = Path(
    os.environ.get("X2_ULTRA_REFERENCE_DIR", str(REPO_ROOT / "reference_data" / "x2_walk_reference"))
).expanduser()


A2_STANDING_POSE = {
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
    "waist_yaw_joint": 0.0143,
    "waist_pitch_joint": -0.0227,
    "waist_roll_joint": 0.0177,
    "head_yaw_joint": -0.0001,
    "head_pitch_joint": 0.0157,
    "left_shoulder_pitch_joint": 0.3964,
    "left_shoulder_roll_joint": -0.0113,
    "left_shoulder_yaw_joint": -0.0101,
    "left_elbow_joint": -1.168,
    "left_wrist_yaw_joint": 0.0041,
    "left_wrist_pitch_joint": 0.0151,
    "left_wrist_roll_joint": -0.002,
    "right_shoulder_pitch_joint": 0.3951,
    "right_shoulder_roll_joint": 0.0131,
    "right_shoulder_yaw_joint": 0.0138,
    "right_elbow_joint": -1.1667,
    "right_wrist_yaw_joint": -0.003,
    "right_wrist_pitch_joint": 0.0158,
    "right_wrist_roll_joint": 0.0014,
}


parser = argparse.ArgumentParser(description="Probe full-body standing poses for the X2/A2 model.")
parser.add_argument("--task", type=str, default="A2-Velocity-Flat-Manager-Play-v0", help="Gym task id.")
parser.add_argument("--pose", choices=["a2", "recorded"], default="recorded", help="Pose source to hold.")
parser.add_argument("--reference_dir", type=Path, default=DEFAULT_REFERENCE_DIR, help="Converted reference data directory.")
parser.add_argument("--frame", type=int, default=0, help="Reference frame for --pose recorded.")
parser.add_argument("--max_steps", type=int, default=300, help="Number of 50 Hz env steps to run.")
parser.add_argument("--log_interval", type=int, default=25, help="Print diagnostics every N env steps.")
parser.add_argument("--real_time", action="store_true", default=False, help="Sleep to match wall-clock env step rate.")
parser.add_argument("--camera_eye", type=float, nargs=3, default=(2.2, -3.0, 1.4), help="Viewer camera eye xyz.")
parser.add_argument("--camera_target", type=float, nargs=3, default=(0.0, 0.0, 0.45), help="Viewer camera target xyz.")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric/USD cloning for easier visual debugging.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()


app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import a2_walking.tasks  # noqa: F401


def _get_robot(unwrapped: Any):
    if hasattr(unwrapped, "robot"):
        return unwrapped.robot
    return unwrapped.scene["robot"]


def _disable_terminations(env_cfg: Any) -> None:
    if not hasattr(env_cfg, "terminations") or env_cfg.terminations is None:
        return
    for name in list(vars(env_cfg.terminations).keys()):
        if not name.startswith("_"):
            setattr(env_cfg.terminations, name, None)
    if hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = 1.0e6


def _load_recorded_pose(reference_dir: Path, frame: int) -> dict[str, float]:
    path = reference_dir / "hal_full_state_position.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing recorded full-body pose file: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no data rows.")
    frame = max(0, min(frame, len(rows) - 1))
    return {name: float(value) for name, value in rows[frame].items() if name != "time"}


def _make_pose_targets(robot, pose: dict[str, float]) -> torch.Tensor:
    targets = robot.data.default_joint_pos.clone()
    name_to_index = {name: index for index, name in enumerate(robot.data.joint_names)}
    missing = []
    for name, value in pose.items():
        if name in name_to_index:
            targets[:, name_to_index[name]] = value
        else:
            missing.append(name)
    if missing:
        print(f"[WARN] Pose has {len(missing)} joints not present in the USD: {missing}")
    return targets


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=1,
        use_fabric=not args_cli.disable_fabric,
    )
    _disable_terminations(env_cfg)
    env_cfg.scene.num_envs = 1
    if hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = 1.0e6

    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped
    robot = _get_robot(unwrapped)
    env.reset()
    unwrapped.sim.set_camera_view(eye=list(args_cli.camera_eye), target=list(args_cli.camera_target))

    if args_cli.pose == "a2":
        pose = A2_STANDING_POSE
    else:
        pose = _load_recorded_pose(args_cli.reference_dir, args_cli.frame)

    targets = _make_pose_targets(robot, pose)
    print("\n=== X2 Stand Probe ===")
    print(f"task: {args_cli.task}")
    print(f"pose: {args_cli.pose}")
    print(f"reference_dir: {args_cli.reference_dir}")
    print(f"frame: {args_cli.frame}")
    print(f"controlled joints: {len(pose)}")
    print(f"robot joints: {len(robot.data.joint_names)}")
    print("\n--- Diagnostics ---")

    zero_actions = torch.zeros(env.action_space.shape, device=unwrapped.device)
    min_root_height = float("inf")
    for step in range(args_cli.max_steps):
        start = time.time()
        with torch.inference_mode():
            for _substep in range(unwrapped.cfg.decimation):
                robot.set_joint_position_target(targets)
                unwrapped.scene.write_data_to_sim()
                unwrapped.sim.step(render=False)
                unwrapped.scene.update(dt=unwrapped.physics_dt)
                if unwrapped.sim.has_gui():
                    unwrapped.sim.render()
            # Keep manager buffers alive for markers/cameras without using its action targets.
            _ = zero_actions

        root_z = float(robot.data.root_pos_w[0, 2])
        min_root_height = min(min_root_height, root_z)
        if step % args_cli.log_interval == 0:
            joint_err = torch.abs(robot.data.joint_pos - targets)
            print(
                f"step={step:05d} root_z={root_z: .3f} "
                f"sim_vx={float(robot.data.root_lin_vel_w[0, 0]): .3f} "
                f"joint_err_mean={float(torch.mean(joint_err[0])): .4f} "
                f"joint_err_max={float(torch.max(joint_err[0])): .4f}"
            )

        if args_cli.real_time:
            sleep_time = unwrapped.step_dt - (time.time() - start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    env.close()
    print("\n=== Stand Probe Summary ===")
    print(f"min_root_height0: {min_root_height:.4f}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
