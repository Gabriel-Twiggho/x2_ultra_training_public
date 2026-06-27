"""Playback recorded X2 walking references in IsaacLab before PPO training.

Run from the project root, for example:

    <ISAACLAB_DIR>/isaaclab.sh -p scripts/debug/reference_playback.py \
        --task A2-Velocity-Flat-Manager-Play-v0 --mode raw-pd --real_time

Four modes are supported:

``kinematic``
    Writes the recorded root pose and joint positions directly into the sim each
    frame. This is for visualizing a reference clip without balance feedback.

``raw-pd``
    Bypasses the RL action manager and directly sends recorded leg joint
    positions as PD targets. This is the cleanest joint order/sign/model check.

``action``
    Converts the same recorded positions into normalized actions using the
    current manager action scale and default offset, clips to [-1, 1], and
    steps the environment normally. This checks whether PPO's action space can
    reproduce the reference.

``hold-default`` / ``hold-reference``
    Hold one standing pose without walking. These are first-line checks for
    whether the robot model, spawn height, contacts, and PD gains can maintain
    static balance before we blame a gait reference.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_DIR = Path(
    os.environ.get("X2_ULTRA_REFERENCE_DIR", str(REPO_ROOT / "reference_data" / "x2_walk_reference"))
).expanduser()


parser = argparse.ArgumentParser(description="Play an X2 HAL walking reference in IsaacLab.")
parser.add_argument("--task", type=str, default="A2-Velocity-Flat-Manager-Play-v0", help="Gym task id.")
parser.add_argument(
    "--reference_dir",
    type=Path,
    default=DEFAULT_REFERENCE_DIR,
    help="Directory produced by convert_rosbag_to_reference.py.",
)
parser.add_argument(
    "--mode",
    choices=["kinematic", "raw-pd", "action", "hold-default", "hold-reference"],
    default="raw-pd",
    help="Playback path to validate.",
)
parser.add_argument(
    "--control_scope",
    choices=["legs", "arms", "fullbody"],
    default="legs",
    help="Joints to command in raw-pd/hold-reference modes. Action mode uses the env action joints.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments. Diagnostics use env 0.")
parser.add_argument("--start_frame", type=int, default=0, help="First reference frame to play.")
parser.add_argument(
    "--max_frames",
    type=int,
    default=0,
    help="Maximum frames to play. Use 0 for the rest of the clip.",
)
parser.add_argument("--loop", action="store_true", default=False, help="Loop the selected clip until the app closes.")
parser.add_argument("--settle_time", type=float, default=0.5, help="Seconds to hold default pose before playback.")
parser.add_argument(
    "--settle_pose",
    choices=["default", "reference"],
    default="reference",
    help="Pose to hold during the pre-playback settle period.",
)
parser.add_argument("--spawn_z", type=float, default=0.0, help="Override robot reset root z. Use 0 to keep env cfg.")
parser.add_argument("--log_interval", type=int, default=25, help="Print diagnostics every N reference frames.")
parser.add_argument("--real_time", action="store_true", default=False, help="Sleep to match wall-clock 50 Hz playback.")
parser.add_argument(
    "--disable_resets",
    action="store_true",
    default=False,
    help="Disable configured termination terms in action mode so falls do not reset automatically.",
)
parser.add_argument("--zero_gravity", action="store_true", default=False, help="Set sim gravity to zero for playback.")
parser.add_argument("--video", action="store_true", default=False, help="Record video.")
parser.add_argument("--video_dir", type=Path, default=REPO_ROOT / "logs" / "reference_playback")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric/USD cloning for easier visual debugging.",
)
parser.add_argument("--camera_eye", type=float, nargs=3, default=(2.2, -3.0, 1.3), help="Viewer camera eye xyz.")
parser.add_argument("--camera_target", type=float, nargs=3, default=(0.0, 0.0, 0.45), help="Viewer camera target xyz.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz
from isaaclab_tasks.utils import parse_env_cfg

import a2_walking.tasks  # noqa: F401


def _read_csv_header(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing reference file: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"{path} is empty.") from exc


def _load_csv_columns(path: Path, columns: list[str]) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing reference file: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = [name for name in columns if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        rows = [[float(row[name]) for name in columns] for row in reader]
    if not rows:
        raise ValueError(f"{path} has no data rows.")
    return np.asarray(rows, dtype=np.float32)


def _load_base_footprint(path: Path) -> np.ndarray:
    columns = ["x", "y", "yaw", "vx", "vy", "wz"]
    return _load_csv_columns(path, columns)


def _reference_position_file_for_scope(control_scope: str) -> str:
    return {
        "legs": "hal_leg_state_position.csv",
        "arms": "hal_arm_state_position.csv",
        "fullbody": "hal_full_state_position.csv",
    }[control_scope]


def _get_robot(unwrapped: Any):
    if hasattr(unwrapped, "robot"):
        return unwrapped.robot
    return unwrapped.scene["robot"]


def _get_action_term(unwrapped: Any):
    if not hasattr(unwrapped, "action_manager"):
        raise RuntimeError("Action playback requires a manager-based environment with an action_manager.")
    return unwrapped.action_manager.get_term("joint_pos")


def _as_2d_tensor(value: torch.Tensor | float, num_envs: int, action_dim: int, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.reshape(1, 1).repeat(num_envs, action_dim).to(device)
        if value.ndim == 1:
            return value.reshape(1, -1).repeat(num_envs, 1).to(device)
        return value.to(device)
    return torch.full((num_envs, action_dim), float(value), device=device)


def _disable_terminations(env_cfg: Any) -> None:
    if not hasattr(env_cfg, "terminations"):
        return
    for name in list(vars(env_cfg.terminations).keys()):
        if not name.startswith("_"):
            setattr(env_cfg.terminations, name, None)
    if hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = 1.0e6


def _maybe_disable_randomization(env_cfg: Any) -> None:
    # Keep reset-to-default behavior, but remove startup/interval perturbations if present.
    if not hasattr(env_cfg, "events") or env_cfg.events is None:
        return
    for name in ("physics_material", "add_base_mass", "base_com", "base_external_force_torque", "push_robot"):
        if hasattr(env_cfg.events, name):
            setattr(env_cfg.events, name, None)


def _override_spawn_z(env_cfg: Any, spawn_z: float) -> None:
    if spawn_z <= 0.0:
        return
    robot_cfg = env_cfg.scene.robot
    x, y, _ = robot_cfg.init_state.pos
    robot_cfg.init_state.pos = (x, y, spawn_z)


def _maybe_zero_gravity(env_cfg: Any) -> None:
    if args_cli.zero_gravity and hasattr(env_cfg, "sim"):
        env_cfg.sim.gravity = (0.0, 0.0, 0.0)


def _infer_reference_dt(reference_dir: Path, fallback: float) -> float:
    time_path = reference_dir / "time.csv"
    if not time_path.exists():
        return fallback
    try:
        times = _load_csv_columns(time_path, ["time"]).reshape(-1)
    except (OSError, ValueError):
        return fallback
    if len(times) < 2:
        return fallback
    return float(np.median(np.diff(times)))


def _frame_slice(total_frames: int) -> tuple[int, int]:
    start = max(0, min(args_cli.start_frame, total_frames - 1))
    if args_cli.max_frames > 0:
        end = min(total_frames, start + args_cli.max_frames)
    else:
        end = total_frames
    if start >= end:
        raise ValueError(f"Invalid frame window: start={start}, end={end}, total={total_frames}")
    return start, end


def _print_header(
    env,
    joint_names: list[str],
    start_frame: int,
    end_frame: int,
    reference_dt: float,
    env_step_dt: float,
) -> None:
    print("\n=== X2 Reference Playback ===")
    print(f"task: {args_cli.task}")
    print(f"mode: {args_cli.mode}")
    print(f"reference_dir: {args_cli.reference_dir}")
    print(f"frames: {start_frame}..{end_frame - 1} ({end_frame - start_frame} frames)")
    print(f"reference_dt: {reference_dt:.5f}s")
    print(f"env_step_dt: {env_step_dt:.5f}s")
    print(f"num_envs: {env.unwrapped.num_envs}")
    print(f"resets: {'disabled' if args_cli.disable_resets else 'normal'}")
    print(f"control_scope: {args_cli.control_scope}")
    print(f"settle_pose: {args_cli.settle_pose}")
    print(f"gravity: {'zero' if args_cli.zero_gravity else 'normal'}")
    if args_cli.spawn_z > 0.0:
        print(f"spawn_z override: {args_cli.spawn_z:.3f}")
    if abs(reference_dt - env_step_dt) > 1.0e-4:
        print("[WARN] Reference rate does not match env step rate; playback uses one reference frame per env step.")
    print("\n--- Joint Order ---")
    for index, name in enumerate(joint_names):
        print(f"{index:02d}: {name}")


def _print_action_scale(action_term: Any) -> None:
    scale = _as_2d_tensor(action_term._scale, action_term.num_envs, action_term.action_dim, action_term.device)[0]
    offset = _as_2d_tensor(action_term._offset, action_term.num_envs, action_term.action_dim, action_term.device)[0]
    print("\n--- Action Mode Scale / Offset ---")
    for index, name in enumerate(action_term._joint_names):
        print(f"{index:02d} {name}: offset={float(offset[index]): .4f}, scale={float(scale[index]): .4f}")


def _print_target_ranges(joint_names: list[str], reference_pos_np: np.ndarray, default_pos: torch.Tensor) -> None:
    print("\n--- Reference Target Ranges ---")
    for index, name in enumerate(joint_names):
        values = reference_pos_np[:, index]
        default = float(default_pos[index])
        print(
            f"{index:02d} {name:28s} "
            f"default={default: .4f} ref0={values[0]: .4f} "
            f"min={np.min(values): .4f} max={np.max(values): .4f} "
            f"delta0={values[0] - default: .4f}"
        )


def _sim_forward_velocity(robot) -> torch.Tensor:
    return robot.data.root_lin_vel_w[:, 0]


def _root_roll_pitch(robot) -> tuple[float, float]:
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
    return float(roll[0]), float(pitch[0])


def _diagnostic_line(
    frame: int,
    sim_time_s: float,
    robot,
    joint_ids,
    targets: torch.Tensor,
    base_ref: np.ndarray,
    clip_fraction: float,
    resets: int,
) -> str:
    joint_pos = robot.data.joint_pos[:, joint_ids]
    abs_error = torch.abs(joint_pos - targets)
    root_z = float(robot.data.root_pos_w[0, 2])
    root_roll, root_pitch = _root_roll_pitch(robot)
    sim_vx = float(_sim_forward_velocity(robot)[0])
    ref_vx = float(base_ref[frame, 3])
    return (
        f"frame={frame:04d} t={sim_time_s:6.2f}s "
        f"root_z={root_z: .3f} "
        f"roll={root_roll: .3f} pitch={root_pitch: .3f} "
        f"joint_err_mean={float(torch.mean(abs_error[0])): .4f} "
        f"joint_err_max={float(torch.max(abs_error[0])): .4f} "
        f"sim_vx={sim_vx: .3f} ref_vx={ref_vx: .3f} "
        f"clip={clip_fraction: .3f} resets={resets}"
    )


def _teleport_joints_to_target(robot, joint_ids, target: torch.Tensor) -> None:
    joint_pos = target.unsqueeze(0).repeat(robot.num_instances, 1)
    joint_vel = torch.zeros_like(joint_pos)
    robot.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=joint_ids)
    robot.set_joint_position_target(joint_pos, joint_ids=joint_ids)


def _start_video_recording(env, video_name: str) -> None:
    if hasattr(env, "start_recording"):
        env.start_recording(video_name)


def _capture_video_frame(env) -> None:
    if getattr(env, "recording", False) and hasattr(env, "_capture_frame"):
        env._capture_frame()


def _stop_video_recording(env) -> None:
    if getattr(env, "recording", False) and hasattr(env, "stop_recording"):
        env.stop_recording()


def _target_to_action(action_term: Any, target: torch.Tensor) -> torch.Tensor:
    scale = _as_2d_tensor(action_term._scale, action_term.num_envs, action_term.action_dim, action_term.device)
    offset = _as_2d_tensor(action_term._offset, action_term.num_envs, action_term.action_dim, action_term.device)
    raw_actions = (target.unsqueeze(0).repeat(action_term.num_envs, 1) - offset) / scale
    return torch.clamp(raw_actions, -1.0, 1.0)


def _settle_pose(env, robot, joint_ids, settle_target: torch.Tensor, settle_steps: int, real_time: bool) -> None:
    if settle_steps <= 0:
        return
    for _ in range(settle_steps):
        start = time.time()
        if args_cli.mode == "action":
            action_term = _get_action_term(env.unwrapped)
            env.step(_target_to_action(action_term, settle_target))
        else:
            targets = settle_target.unsqueeze(0).repeat(env.unwrapped.num_envs, 1)
            for _ in range(env.unwrapped.cfg.decimation):
                robot.set_joint_position_target(targets, joint_ids=joint_ids)
                env.unwrapped.scene.write_data_to_sim()
                env.unwrapped.sim.step(render=False)
                if env.unwrapped.sim.has_gui():
                    env.unwrapped.sim.render()
                env.unwrapped.scene.update(dt=env.unwrapped.physics_dt)
        if real_time:
            sleep_time = env.unwrapped.step_dt - (time.time() - start)
            if sleep_time > 0:
                time.sleep(sleep_time)


def _run_hold(env, robot, joint_ids, target: torch.Tensor, base_ref: np.ndarray, frame: int, hold_steps: int):
    min_root_height = float("inf")
    max_joint_error = 0.0
    sum_joint_error = 0.0
    sample_count = 0
    target_batch = target.unsqueeze(0).repeat(env.unwrapped.num_envs, 1)

    while simulation_app.is_running():
        for step in range(hold_steps):
            if not simulation_app.is_running():
                break
            start = time.time()
            with torch.inference_mode():
                for _ in range(env.unwrapped.cfg.decimation):
                    robot.set_joint_position_target(target_batch, joint_ids=joint_ids)
                    env.unwrapped.scene.write_data_to_sim()
                    env.unwrapped.sim.step(render=False)
                    if env.unwrapped.sim.has_gui():
                        env.unwrapped.sim.render()
                    env.unwrapped.scene.update(dt=env.unwrapped.physics_dt)
                _capture_video_frame(env)

                joint_pos = robot.data.joint_pos[:, joint_ids]
                abs_error = torch.abs(joint_pos - target_batch)
                min_root_height = min(min_root_height, float(robot.data.root_pos_w[0, 2]))
                max_joint_error = max(max_joint_error, float(torch.max(abs_error[0])))
                sum_joint_error += float(torch.mean(abs_error[0]))
                sample_count += 1

                if step % args_cli.log_interval == 0 or step == hold_steps - 1:
                    print(
                        _diagnostic_line(
                            frame,
                            step * env.unwrapped.step_dt,
                            robot,
                            joint_ids,
                            target_batch,
                            base_ref,
                            0.0,
                            0,
                        )
                    )

            if args_cli.real_time:
                sleep_time = env.unwrapped.step_dt - (time.time() - start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        break

    return {
        "min_root_height": min_root_height,
        "mean_joint_error": sum_joint_error / max(sample_count, 1),
        "max_joint_error": max_joint_error,
        "mean_abs_vx_error": 0.0,
        "reset_count": 0,
        "max_clip_fraction": 0.0,
    }


def _run_raw_pd(env, robot, joint_ids, ref_pos: torch.Tensor, base_ref: np.ndarray, start_frame: int, end_frame: int):
    min_root_height = float("inf")
    max_joint_error = 0.0
    sum_joint_error = 0.0
    sum_abs_vx_error = 0.0
    sample_count = 0
    target = torch.zeros((env.unwrapped.num_envs, len(joint_ids)), device=env.unwrapped.device)

    while simulation_app.is_running():
        for frame in range(start_frame, end_frame):
            if not simulation_app.is_running():
                break
            start = time.time()
            target[:] = ref_pos[frame].unsqueeze(0)

            with torch.inference_mode():
                for _ in range(env.unwrapped.cfg.decimation):
                    robot.set_joint_position_target(target, joint_ids=joint_ids)
                    env.unwrapped.scene.write_data_to_sim()
                    env.unwrapped.sim.step(render=False)
                    if env.unwrapped.sim.has_gui():
                        env.unwrapped.sim.render()
                    env.unwrapped.scene.update(dt=env.unwrapped.physics_dt)
                _capture_video_frame(env)

                joint_pos = robot.data.joint_pos[:, joint_ids]
                abs_error = torch.abs(joint_pos - target)
                min_root_height = min(min_root_height, float(robot.data.root_pos_w[0, 2]))
                max_joint_error = max(max_joint_error, float(torch.max(abs_error[0])))
                sum_joint_error += float(torch.mean(abs_error[0]))
                sum_abs_vx_error += abs(float(_sim_forward_velocity(robot)[0]) - float(base_ref[frame, 3]))
                sample_count += 1

                if (frame - start_frame) % args_cli.log_interval == 0 or frame == end_frame - 1:
                    sim_time_s = (frame - start_frame) * env.unwrapped.step_dt
                    print(_diagnostic_line(frame, sim_time_s, robot, joint_ids, target, base_ref, 0.0, 0))

            if args_cli.real_time:
                sleep_time = env.unwrapped.step_dt - (time.time() - start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        if not args_cli.loop:
            break

    return {
        "min_root_height": min_root_height,
        "mean_joint_error": sum_joint_error / max(sample_count, 1),
        "max_joint_error": max_joint_error,
        "mean_abs_vx_error": sum_abs_vx_error / max(sample_count, 1),
        "reset_count": 0,
        "max_clip_fraction": 0.0,
    }


def _run_kinematic(env, robot, joint_ids, ref_pos: torch.Tensor, base_ref: np.ndarray, start_frame: int, end_frame: int):
    min_root_height = float("inf")
    max_joint_error = 0.0
    sum_joint_error = 0.0
    sum_abs_vx_error = 0.0
    sample_count = 0
    num_envs = env.unwrapped.num_envs
    device = env.unwrapped.device
    root_height = float(robot.data.root_pos_w[0, 2])
    x0 = float(base_ref[start_frame, 0])
    y0 = float(base_ref[start_frame, 1])
    yaw0 = float(base_ref[start_frame, 2])
    origins = env.unwrapped.scene.env_origins
    zero_root_vel = torch.zeros((num_envs, 6), device=device)

    while simulation_app.is_running():
        for frame in range(start_frame, end_frame):
            if not simulation_app.is_running():
                break
            start = time.time()
            target = ref_pos[frame].unsqueeze(0).repeat(num_envs, 1)

            root_pose = torch.zeros((num_envs, 7), device=device)
            root_pose[:, 0] = origins[:, 0] + float(base_ref[frame, 0]) - x0
            root_pose[:, 1] = origins[:, 1] + float(base_ref[frame, 1]) - y0
            root_pose[:, 2] = origins[:, 2] + root_height
            yaw = torch.full((num_envs,), float(base_ref[frame, 2]) - yaw0, device=device)
            zeros = torch.zeros_like(yaw)
            root_pose[:, 3:7] = quat_from_euler_xyz(zeros, zeros, yaw)

            with torch.inference_mode():
                robot.write_root_pose_to_sim(root_pose)
                robot.write_root_velocity_to_sim(zero_root_vel)
                robot.write_joint_state_to_sim(target, torch.zeros_like(target), joint_ids=joint_ids)
                robot.set_joint_position_target(target, joint_ids=joint_ids)
                env.unwrapped.scene.write_data_to_sim()
                env.unwrapped.sim.step(render=False)
                if env.unwrapped.sim.has_gui():
                    env.unwrapped.sim.render()
                env.unwrapped.scene.update(dt=env.unwrapped.physics_dt)
                _capture_video_frame(env)

                joint_pos = robot.data.joint_pos[:, joint_ids]
                abs_error = torch.abs(joint_pos - target)
                min_root_height = min(min_root_height, float(robot.data.root_pos_w[0, 2]))
                max_joint_error = max(max_joint_error, float(torch.max(abs_error[0])))
                sum_joint_error += float(torch.mean(abs_error[0]))
                sum_abs_vx_error += abs(float(_sim_forward_velocity(robot)[0]) - float(base_ref[frame, 3]))
                sample_count += 1

                if (frame - start_frame) % args_cli.log_interval == 0 or frame == end_frame - 1:
                    sim_time_s = (frame - start_frame) * env.unwrapped.step_dt
                    print(_diagnostic_line(frame, sim_time_s, robot, joint_ids, target, base_ref, 0.0, 0))

            if args_cli.real_time:
                sleep_time = env.unwrapped.step_dt - (time.time() - start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        if not args_cli.loop:
            break

    return {
        "min_root_height": min_root_height,
        "mean_joint_error": sum_joint_error / max(sample_count, 1),
        "max_joint_error": max_joint_error,
        "mean_abs_vx_error": sum_abs_vx_error / max(sample_count, 1),
        "reset_count": 0,
        "max_clip_fraction": 0.0,
    }


def _run_action(env, robot, action_term, ref_pos: torch.Tensor, base_ref: np.ndarray, start_frame: int, end_frame: int):
    scale = _as_2d_tensor(action_term._scale, action_term.num_envs, action_term.action_dim, action_term.device)
    offset = _as_2d_tensor(action_term._offset, action_term.num_envs, action_term.action_dim, action_term.device)
    joint_ids = action_term._joint_ids

    min_root_height = float("inf")
    max_joint_error = 0.0
    sum_joint_error = 0.0
    sum_abs_vx_error = 0.0
    max_clip_fraction = 0.0
    reset_count = 0
    sample_count = 0
    clip_counts = torch.zeros(action_term.action_dim, dtype=torch.float32, device=env.unwrapped.device)
    max_abs_raw_action = torch.zeros(action_term.action_dim, dtype=torch.float32, device=env.unwrapped.device)
    target = torch.zeros((env.unwrapped.num_envs, action_term.action_dim), device=env.unwrapped.device)

    while simulation_app.is_running():
        for frame in range(start_frame, end_frame):
            if not simulation_app.is_running():
                break
            start = time.time()
            target[:] = ref_pos[frame].unsqueeze(0)
            raw_actions = (target - offset) / scale
            clipped_actions = torch.clamp(raw_actions, -1.0, 1.0)
            clip_fraction = float(torch.mean((torch.abs(raw_actions[0]) > 1.0).float()))
            max_clip_fraction = max(max_clip_fraction, clip_fraction)
            clip_counts += (torch.abs(raw_actions[0]) > 1.0).float()
            max_abs_raw_action = torch.maximum(max_abs_raw_action, torch.abs(raw_actions[0]))

            with torch.inference_mode():
                _, _, terminated, truncated, _ = env.step(clipped_actions)
                reset_count += int(torch.logical_or(terminated, truncated)[0])

                applied_target = offset + scale * clipped_actions
                joint_pos = robot.data.joint_pos[:, joint_ids]
                abs_error = torch.abs(joint_pos - applied_target)
                min_root_height = min(min_root_height, float(robot.data.root_pos_w[0, 2]))
                max_joint_error = max(max_joint_error, float(torch.max(abs_error[0])))
                sum_joint_error += float(torch.mean(abs_error[0]))
                sum_abs_vx_error += abs(float(_sim_forward_velocity(robot)[0]) - float(base_ref[frame, 3]))
                sample_count += 1

                if (frame - start_frame) % args_cli.log_interval == 0 or frame == end_frame - 1:
                    sim_time_s = (frame - start_frame) * env.unwrapped.step_dt
                    print(
                        _diagnostic_line(
                            frame,
                            sim_time_s,
                            robot,
                            joint_ids,
                            applied_target,
                            base_ref,
                            clip_fraction,
                            reset_count,
                        )
                    )

            if args_cli.real_time:
                sleep_time = env.unwrapped.step_dt - (time.time() - start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        if not args_cli.loop:
            break

    return {
        "min_root_height": min_root_height,
        "mean_joint_error": sum_joint_error / max(sample_count, 1),
        "max_joint_error": max_joint_error,
        "mean_abs_vx_error": sum_abs_vx_error / max(sample_count, 1),
        "reset_count": reset_count,
        "max_clip_fraction": max_clip_fraction,
        "clip_fraction_by_joint": (clip_counts / max(sample_count, 1)).detach().cpu().tolist(),
        "max_abs_raw_action_by_joint": max_abs_raw_action.detach().cpu().tolist(),
        "action_joint_names": list(action_term._joint_names),
    }


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    _maybe_disable_randomization(env_cfg)
    _override_spawn_z(env_cfg, args_cli.spawn_z)
    _maybe_zero_gravity(env_cfg)
    if args_cli.disable_resets:
        _disable_terminations(env_cfg)

    env_cfg.scene.num_envs = args_cli.num_envs
    if hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 1.0e6 if args_cli.loop else 120.0)

    render_mode = "rgb_array" if args_cli.video else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    video_folder = None
    if args_cli.video:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_folder = args_cli.video_dir / f"{timestamp}_{args_cli.reference_dir.name}_{args_cli.mode}"
        reference_fps = max(1, int(round(1.0 / _infer_reference_dt(args_cli.reference_dir, 1.0 / 50.0))))
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_folder),
            episode_trigger=lambda episode: False,
            video_length=1_000_000,
            name_prefix="reference-playback",
            fps=reference_fps,
            disable_logger=True,
        )
        print(f"[INFO] Recording video to: {video_folder.resolve()}")

    unwrapped = env.unwrapped
    robot = _get_robot(unwrapped)
    if unwrapped.sim.has_gui():
        unwrapped.sim.set_camera_view(eye=list(args_cli.camera_eye), target=list(args_cli.camera_target))

    if args_cli.mode == "action":
        if args_cli.control_scope != "legs":
            print("[WARN] Action mode ignores --control_scope and uses the env action joints.")
        action_term = _get_action_term(unwrapped)
        leg_joint_names = list(action_term._joint_names)
        leg_joint_ids = action_term._joint_ids
    else:
        action_term = None
        reference_file = _reference_position_file_for_scope(args_cli.control_scope)
        leg_joint_names = _read_csv_header(args_cli.reference_dir / reference_file)
        leg_joint_ids, resolved_names = robot.find_joints(leg_joint_names, preserve_order=True)
        leg_joint_names = list(resolved_names)

    reference_file = _reference_position_file_for_scope(args_cli.control_scope)
    if args_cli.mode == "action":
        reference_file = "hal_full_state_position.csv"
    reference_pos_np = _load_csv_columns(args_cli.reference_dir / reference_file, leg_joint_names)
    base_ref = _load_base_footprint(args_cli.reference_dir / "base_footprint.csv")
    total_frames = min(len(reference_pos_np), len(base_ref))
    start_frame, end_frame = _frame_slice(total_frames)
    reference_dt = _infer_reference_dt(args_cli.reference_dir, unwrapped.step_dt)

    env.reset()
    _print_header(env, leg_joint_names, start_frame, end_frame, reference_dt, unwrapped.step_dt)
    default_pos = robot.data.default_joint_pos[0, leg_joint_ids]
    _print_target_ranges(leg_joint_names, reference_pos_np[start_frame:end_frame], default_pos)
    if action_term is not None:
        _print_action_scale(action_term)

    reference_pos = torch.as_tensor(reference_pos_np, dtype=torch.float32, device=unwrapped.device)
    settle_steps = max(0, int(round(args_cli.settle_time / unwrapped.step_dt)))
    settle_target = (
        reference_pos[start_frame]
        if args_cli.settle_pose == "reference" and args_cli.mode != "hold-default"
        else default_pos
    )
    _teleport_joints_to_target(robot, leg_joint_ids, settle_target)
    _settle_pose(env, robot, leg_joint_ids, settle_target, settle_steps, args_cli.real_time)
    if args_cli.video:
        _start_video_recording(env, "reference-playback")
        _capture_video_frame(env)

    print("\n--- Playback Diagnostics ---")
    if args_cli.mode == "hold-default":
        hold_steps = end_frame - start_frame if args_cli.max_frames > 0 else max(1, int(round(5.0 / unwrapped.step_dt)))
        summary = _run_hold(env, robot, leg_joint_ids, default_pos, base_ref, start_frame, hold_steps)
    elif args_cli.mode == "hold-reference":
        hold_steps = end_frame - start_frame if args_cli.max_frames > 0 else max(1, int(round(5.0 / unwrapped.step_dt)))
        summary = _run_hold(env, robot, leg_joint_ids, reference_pos[start_frame], base_ref, start_frame, hold_steps)
    elif args_cli.mode == "kinematic":
        summary = _run_kinematic(env, robot, leg_joint_ids, reference_pos, base_ref, start_frame, end_frame)
    elif args_cli.mode == "raw-pd":
        summary = _run_raw_pd(env, robot, leg_joint_ids, reference_pos, base_ref, start_frame, end_frame)
    else:
        summary = _run_action(env, robot, action_term, reference_pos, base_ref, start_frame, end_frame)

    _stop_video_recording(env)
    env.close()

    print("\n=== Playback Summary ===")
    print(f"mode: {args_cli.mode}")
    print(f"frames_played: {end_frame - start_frame}")
    print(f"min_root_height0: {summary['min_root_height']:.4f}")
    print(f"mean_joint_error0: {summary['mean_joint_error']:.5f} rad")
    print(f"max_joint_error0: {summary['max_joint_error']:.5f} rad")
    print(f"mean_abs_vx_error0: {summary['mean_abs_vx_error']:.5f} m/s")
    print(f"reset_count0: {summary['reset_count']}")
    print(f"max_action_clip_fraction0: {summary['max_clip_fraction']:.4f}")
    if "clip_fraction_by_joint" in summary:
        print("\n--- Action Clipping By Joint ---")
        for name, clip_frac, max_abs in zip(
            summary["action_joint_names"],
            summary["clip_fraction_by_joint"],
            summary["max_abs_raw_action_by_joint"],
        ):
            print(f"{name:28s} clip_frac={clip_frac: .3f} max_abs_raw_action={max_abs: .3f}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
