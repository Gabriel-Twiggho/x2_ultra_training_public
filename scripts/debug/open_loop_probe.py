"""Open-loop mechanical probes for the A2/X2 walking environment.

Run from the project root, for example:

    <ISAACLAB_DIR>/isaaclab.sh -p scripts/debug/open_loop_probe.py \
        --task A2-Walking-Berkeley-Direct-v1 --probe sign-sweep

The script disables the learned policy and sends hand-authored action pulses
through the same action path used during training:

    target = default_joint_pos + action_scale * action

This makes it useful for checking whether hip/knee/ankle commands can produce
clean foot lift before spending more time on RL reward tuning.
"""

from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher


sys.path.append(os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Run scripted A2/X2 open-loop mechanics probes.")
parser.add_argument("--task", type=str, default="A2-Walking-Berkeley-Direct-v1", help="Gym task id.")
parser.add_argument(
    "--agent",
    type=str,
    default="rsl_rl_cfg_entry_point",
    help="Name of the RSL-RL agent configuration entry point.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument(
    "--probe",
    type=str,
    default="sign-sweep",
    choices=[
        "stand",
        "left-hip",
        "right-hip",
        "left-knee",
        "right-knee",
        "left-ankle-pitch",
        "right-ankle-pitch",
        "left-ankle-roll",
        "right-ankle-roll",
        "left-hip-knee",
        "right-hip-knee",
        "left-swing",
        "right-swing",
        "sign-sweep",
    ],
    help="Scripted action pattern to run.",
)
parser.add_argument("--settle_time", type=float, default=2.0, help="Seconds of zero action before probing.")
parser.add_argument("--pulse_time", type=float, default=1.0, help="Seconds per smooth action pulse.")
parser.add_argument("--rest_time", type=float, default=0.7, help="Seconds of zero action between pulses.")
parser.add_argument("--tail_time", type=float, default=1.0, help="Seconds of zero action after the final pulse.")
parser.add_argument("--hip_action", type=float, default=0.6, help="Action value for hip-pitch swing probes.")
parser.add_argument("--knee_action", type=float, default=0.6, help="Action value for knee swing probes.")
parser.add_argument("--ankle_action", type=float, default=-0.3, help="Action value for ankle-pitch swing probes.")
parser.add_argument("--amplitude", type=float, default=0.6, help="Action value for single-joint sign sweeps.")
parser.add_argument("--invert", action="store_true", default=False, help="Flip the signs of swing probe actions.")
parser.add_argument(
    "--inject_mode",
    type=str,
    default="additive",
    choices=["additive", "override"],
    help="How scripted probe actions combine with the loaded policy action.",
)
parser.add_argument(
    "--disable_resets",
    action="store_true",
    default=False,
    help="Disable fall and timeout resets so the probe can continue after a failure.",
)
parser.add_argument("--keep_commands", action="store_true", default=False, help="Keep configured velocity commands.")
parser.add_argument("--command_x", type=float, default=None, help="Fixed forward command to use for the probe.")
parser.add_argument("--command_y", type=float, default=0.0, help="Fixed lateral command when --command_x is set.")
parser.add_argument("--command_yaw", type=float, default=0.0, help="Fixed yaw-rate command when --command_x is set.")
parser.add_argument(
    "--keep_randomization",
    action="store_true",
    default=False,
    help="Keep configured event randomization.",
)
parser.add_argument("--log_interval", type=int, default=10, help="Print diagnostics every N env steps.")
parser.add_argument("--max_time", type=float, default=None, help="Optional hard stop time in seconds.")
parser.add_argument("--real_time", action="store_true", default=False, help="Run in real time if possible.")
parser.add_argument("--video", action="store_true", default=False, help="Record the probe as a video.")
parser.add_argument("--video_dir", type=str, default="logs/open_loop_probe", help="Directory for recorded videos.")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric/USD cloning for easier visual debugging.",
)
# append RSL-RL cli arguments, including --checkpoint
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import importlib.metadata as metadata
import math
import time
from datetime import datetime

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import a2_walking.tasks  # noqa: F401


installed_version = metadata.version("rsl-rl-lib")


def _clip_action(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _smooth_pulse(time_s: float, start_s: float, duration_s: float, value: float) -> float:
    """Half-sine pulse that starts and ends at zero."""
    if time_s < start_s or time_s >= start_s + duration_s:
        return 0.0
    phase = (time_s - start_s) / duration_s
    return _clip_action(value) * math.sin(math.pi * phase)


def _append_pulse(schedule: list[dict], start_s: float, joints: dict[str, float], duration_s: float) -> float:
    schedule.append({"start": start_s, "duration": duration_s, "joints": joints})
    return start_s + duration_s + args_cli.rest_time


def _build_schedule(joint_names: list[str]) -> tuple[list[dict], float]:
    """Create a list of smooth action pulses and return the required run time."""
    schedule: list[dict] = []
    start = args_cli.settle_time

    if args_cli.probe == "stand":
        return schedule, args_cli.settle_time + args_cli.tail_time

    if args_cli.probe == "sign-sweep":
        for joint_name in joint_names:
            start = _append_pulse(schedule, start, {joint_name: args_cli.amplitude}, args_cli.pulse_time)
            start = _append_pulse(schedule, start, {joint_name: -args_cli.amplitude}, args_cli.pulse_time)
        return schedule, start + args_cli.tail_time

    side = "left" if args_cli.probe.startswith("left") else "right"
    sign = -1.0 if args_cli.invert else 1.0
    hip_pitch = f"{side}_hip_pitch_joint"
    knee = f"{side}_knee_joint"
    ankle_pitch = f"{side}_ankle_pitch_joint"
    ankle_roll = f"{side}_ankle_roll_joint"

    if args_cli.probe.endswith("hip-knee"):
        start = _append_pulse(
            schedule,
            start,
            {hip_pitch: sign * args_cli.hip_action, knee: sign * args_cli.knee_action},
            args_cli.pulse_time,
        )
        start = _append_pulse(
            schedule,
            start,
            {hip_pitch: -sign * args_cli.hip_action, knee: -sign * args_cli.knee_action},
            args_cli.pulse_time,
        )
    elif args_cli.probe.endswith("hip"):
        start = _append_pulse(schedule, start, {hip_pitch: sign * args_cli.hip_action}, args_cli.pulse_time)
        start = _append_pulse(schedule, start, {hip_pitch: -sign * args_cli.hip_action}, args_cli.pulse_time)
    elif args_cli.probe.endswith("knee"):
        start = _append_pulse(schedule, start, {knee: sign * args_cli.knee_action}, args_cli.pulse_time)
        start = _append_pulse(schedule, start, {knee: -sign * args_cli.knee_action}, args_cli.pulse_time)
    elif args_cli.probe.endswith("ankle-pitch"):
        start = _append_pulse(schedule, start, {ankle_pitch: sign * args_cli.amplitude}, args_cli.pulse_time)
        start = _append_pulse(schedule, start, {ankle_pitch: -sign * args_cli.amplitude}, args_cli.pulse_time)
    elif args_cli.probe.endswith("ankle-roll"):
        start = _append_pulse(schedule, start, {ankle_roll: sign * args_cli.amplitude}, args_cli.pulse_time)
        start = _append_pulse(schedule, start, {ankle_roll: -sign * args_cli.amplitude}, args_cli.pulse_time)
    elif args_cli.probe.endswith("swing"):
        start = _append_pulse(
            schedule,
            start,
            {
                hip_pitch: sign * args_cli.hip_action,
                knee: sign * args_cli.knee_action,
                ankle_pitch: sign * args_cli.ankle_action,
            },
            args_cli.pulse_time,
        )
        start = _append_pulse(
            schedule,
            start,
            {
                hip_pitch: -sign * args_cli.hip_action,
                knee: -0.5 * sign * args_cli.knee_action,
                ankle_pitch: -0.5 * sign * args_cli.ankle_action,
            },
            args_cli.pulse_time,
        )
    else:
        raise ValueError(f"Unsupported probe: {args_cli.probe}")

    return schedule, start + args_cli.tail_time


def _actions_from_schedule(
    time_s: float,
    schedule: list[dict],
    joint_name_to_action_index: dict[str, int],
    action_shape: tuple[int, ...],
    device,
) -> torch.Tensor:
    actions = torch.zeros(action_shape, device=device)
    for item in schedule:
        for joint_name, value in item["joints"].items():
            if joint_name not in joint_name_to_action_index:
                raise KeyError(f"Probe joint '{joint_name}' was not found in cfg.leg_joint_names.")
            actions[:, joint_name_to_action_index[joint_name]] += _smooth_pulse(
                time_s, item["start"], item["duration"], value
            )
    return torch.clamp(actions, -1.0, 1.0)


def _compose_actions(policy_actions: torch.Tensor, probe_actions: torch.Tensor) -> torch.Tensor:
    """Combine stabilizing policy actions with scripted probe actions."""
    if args_cli.checkpoint is None:
        return probe_actions

    if args_cli.inject_mode == "additive":
        return torch.clamp(policy_actions + probe_actions, -1.0, 1.0)

    if args_cli.inject_mode == "override":
        active = torch.abs(probe_actions) > 1.0e-4
        return torch.where(active, probe_actions, policy_actions)

    raise ValueError(f"Unsupported injection mode: {args_cli.inject_mode}")


def _format_contact(unwrapped) -> str:
    if not hasattr(unwrapped, "_contact_sensor") or not hasattr(unwrapped, "_contact_foot_body_ids"):
        return "contact=n/a"

    net_forces = unwrapped._contact_sensor.data.net_forces_w_history
    foot_ids = unwrapped._contact_foot_body_ids
    threshold = getattr(unwrapped.cfg, "contact_force_threshold", 1.0)
    contact = torch.max(torch.norm(net_forces[:, :, foot_ids, :], dim=-1), dim=1)[0] > threshold
    if contact.shape[1] >= 2:
        return f"contact=L{int(contact[0, 0])}/R{int(contact[0, 1])}"
    return f"contact={contact[0].int().tolist()}"


def _foot_heights(unwrapped) -> torch.Tensor | None:
    if not hasattr(unwrapped, "_foot_body_ids"):
        return None
    return unwrapped.robot.data.body_pos_w[:, unwrapped._foot_body_ids, 2]


def _print_step(
    step: int,
    time_s: float,
    unwrapped,
    policy_actions: torch.Tensor,
    probe_actions: torch.Tensor,
    final_actions: torch.Tensor,
    targets: torch.Tensor,
    joint_pos: torch.Tensor,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
) -> None:
    root_height = float(unwrapped.robot.data.root_pos_w[0, 2])
    foot_heights = _foot_heights(unwrapped)
    if foot_heights is not None and foot_heights.shape[1] >= 2:
        foot_text = f"foot_z=L{float(foot_heights[0, 0]): .3f}/R{float(foot_heights[0, 1]): .3f}"
    else:
        foot_text = "foot_z=n/a"

    joint_error = torch.abs(targets - joint_pos)
    active = torch.abs(probe_actions[0]) > 1.0e-4
    if torch.any(active):
        max_probe = float(torch.max(torch.abs(probe_actions[0, active])))
        max_joint_error = float(torch.max(joint_error[0, active]))
    else:
        max_probe = 0.0
        max_joint_error = 0.0
    max_policy = float(torch.max(torch.abs(policy_actions[0]))) if policy_actions.numel() else 0.0
    max_final = float(torch.max(torch.abs(final_actions[0]))) if final_actions.numel() else 0.0
    clamp_fraction = float(torch.mean((torch.abs(final_actions[0]) > 0.98).float())) if final_actions.numel() else 0.0

    print(
        f"step={step:04d} t={time_s:6.2f}s "
        f"reward0={float(reward[0]): .4f} "
        f"root_z={root_height: .3f} {foot_text} {_format_contact(unwrapped)} "
        f"max_policy={max_policy: .3f} max_probe={max_probe: .3f} "
        f"max_final={max_final: .3f} clamp={clamp_fraction: .2f} "
        f"probe_joint_error={max_joint_error: .4f} "
        f"done={int(terminated[0])}/{int(truncated[0])}"
    )


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg) -> None:
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = args_cli.device if args_cli.device is not None else agent_cfg.device

    if not args_cli.keep_randomization and hasattr(env_cfg, "events"):
        env_cfg.events = None

    if args_cli.command_x is not None:
        command_ranges = {
            "lin_vel_x_range": (args_cli.command_x, args_cli.command_x),
            "lin_vel_y_range": (args_cli.command_y, args_cli.command_y),
            "ang_vel_z_range": (args_cli.command_yaw, args_cli.command_yaw),
        }
        for field_name, value in command_ranges.items():
            if hasattr(env_cfg, field_name):
                setattr(env_cfg, field_name, value)
    elif not args_cli.keep_commands:
        for field_name in ["lin_vel_x_range", "lin_vel_y_range", "ang_vel_z_range"]:
            if hasattr(env_cfg, field_name):
                setattr(env_cfg, field_name, (0.0, 0.0))

    if args_cli.disable_resets:
        if hasattr(env_cfg, "termination_height"):
            env_cfg.termination_height = -1.0e6
        if hasattr(env_cfg, "episode_length_s"):
            env_cfg.episode_length_s = 1.0e6

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_folder = os.path.join(args_cli.video_dir, f"{timestamp}_{args_cli.probe}")
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_folder,
            step_trigger=lambda step: step == 0,
            video_length=1_000_000,
            disable_logger=True,
        )
        print(f"[INFO] Recording video to: {os.path.abspath(video_folder)}")

    policy = None
    policy_reset = None
    if args_cli.checkpoint is not None:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        resume_path = retrieve_file_path(args_cli.checkpoint)
        print(f"[INFO] Loading policy checkpoint: {resume_path}")

        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        if version.parse(installed_version) >= version.parse("4.0.0"):
            policy_reset = policy.reset
        elif hasattr(runner.alg, "policy"):
            policy_reset = runner.alg.policy.reset
        else:
            policy_reset = runner.alg.actor_critic.reset

    unwrapped = env.unwrapped
    joint_names = list(unwrapped.cfg.leg_joint_names)
    joint_name_to_action_index = {name: index for index, name in enumerate(joint_names)}
    schedule, planned_time = _build_schedule(joint_names)
    run_time = min(planned_time, args_cli.max_time) if args_cli.max_time is not None else planned_time
    total_steps = max(1, math.ceil(run_time / unwrapped.step_dt))
    action_shape = (unwrapped.num_envs, unwrapped.cfg.action_space)

    print("\n=== A2 Open-Loop Probe ===")
    print(f"task: {args_cli.task}")
    print(f"probe: {args_cli.probe}")
    print(f"checkpoint: {args_cli.checkpoint or 'none'}")
    print(f"inject_mode: {args_cli.inject_mode if args_cli.checkpoint else 'scripted-only'}")
    print(f"num_envs: {env_cfg.scene.num_envs}")
    print(f"events: {'kept' if args_cli.keep_randomization else 'disabled'}")
    if args_cli.command_x is not None:
        print(f"commands: fixed vx={args_cli.command_x}, vy={args_cli.command_y}, yaw={args_cli.command_yaw}")
    else:
        print(f"commands: {'kept' if args_cli.keep_commands else 'zeroed'}")
    print(f"resets: {'disabled' if args_cli.disable_resets else 'normal'}")
    print(f"action_scale: {unwrapped.cfg.action_scale}")
    print(f"step_dt: {unwrapped.step_dt}")
    print(f"planned_time: {planned_time:.2f}s")
    print(f"run_time: {run_time:.2f}s")
    print("\n--- Action Order ---")
    for index, joint_name in enumerate(joint_names):
        print(f"{index:02d}: {joint_name}")

    if schedule:
        print("\n--- Pulse Schedule ---")
        for item in schedule:
            joints = ", ".join(f"{name}={value:+.2f}" for name, value in item["joints"].items())
            print(f"t={item['start']:.2f}s for {item['duration']:.2f}s: {joints}")
    else:
        print("\n--- Pulse Schedule ---")
        print("zero action stand only")

    if policy is None:
        env.reset()
        policy_obs = None
    else:
        policy_obs = env.get_observations()

    default_pos = unwrapped.robot.data.default_joint_pos[:, unwrapped._leg_joint_ids]
    root_height_min = torch.full((args_cli.num_envs,), float("inf"), device=unwrapped.device)
    foot_height_max = None
    max_abs_joint_error = torch.zeros(len(joint_names), device=unwrapped.device)
    max_abs_torque = torch.zeros(len(joint_names), device=unwrapped.device)
    max_abs_policy_action = torch.zeros(len(joint_names), device=unwrapped.device)
    max_abs_probe_action = torch.zeros(len(joint_names), device=unwrapped.device)
    max_abs_final_action = torch.zeros(len(joint_names), device=unwrapped.device)

    print("\n--- Step Diagnostics ---")
    for step in range(total_steps):
        if not simulation_app.is_running():
            break

        start_time = time.time()
        time_s = step * unwrapped.step_dt
        with torch.inference_mode():
            if policy is None:
                policy_actions = torch.zeros(action_shape, device=unwrapped.device)
            else:
                policy_actions = policy(policy_obs)

            probe_actions = _actions_from_schedule(
                time_s, schedule, joint_name_to_action_index, action_shape, unwrapped.device
            )
            final_actions = _compose_actions(policy_actions, probe_actions)

            if policy is None:
                _, reward, terminated, truncated, _ = env.step(final_actions)
            else:
                policy_obs, reward, dones, _ = env.step(final_actions)
                terminated = dones
                truncated = torch.zeros_like(dones)
                if policy_reset is not None and torch.any(dones):
                    policy_reset(dones)

            joint_pos = unwrapped.robot.data.joint_pos[:, unwrapped._leg_joint_ids]
            targets = default_pos + unwrapped.cfg.action_scale * final_actions
            joint_error = torch.abs(targets - joint_pos)
            max_abs_joint_error = torch.maximum(max_abs_joint_error, torch.max(joint_error, dim=0)[0])
            max_abs_torque = torch.maximum(
                max_abs_torque,
                torch.max(torch.abs(unwrapped.robot.data.applied_torque[:, unwrapped._leg_joint_ids]), dim=0)[0],
            )
            max_abs_policy_action = torch.maximum(
                max_abs_policy_action, torch.max(torch.abs(policy_actions), dim=0)[0]
            )
            max_abs_probe_action = torch.maximum(max_abs_probe_action, torch.max(torch.abs(probe_actions), dim=0)[0])
            max_abs_final_action = torch.maximum(max_abs_final_action, torch.max(torch.abs(final_actions), dim=0)[0])
            root_height_min = torch.minimum(root_height_min, unwrapped.robot.data.root_pos_w[:, 2])

            foot_heights = _foot_heights(unwrapped)
            if foot_heights is not None:
                current_max = torch.max(foot_heights, dim=0)[0]
                foot_height_max = (
                    current_max if foot_height_max is None else torch.maximum(foot_height_max, current_max)
                )

            if step % args_cli.log_interval == 0 or step == total_steps - 1:
                _print_step(
                    step,
                    time_s,
                    unwrapped,
                    policy_actions,
                    probe_actions,
                    final_actions,
                    targets,
                    joint_pos,
                    reward,
                    terminated,
                    truncated,
                )

        if args_cli.real_time:
            sleep_time = unwrapped.step_dt - (time.time() - start_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

    env.close()

    print("\n=== Probe Summary ===")
    print(f"min_root_height0: {float(root_height_min[0]):.4f}")
    if foot_height_max is not None and foot_height_max.shape[0] >= 2:
        print(f"max_foot_height: left={float(foot_height_max[0]):.4f}, right={float(foot_height_max[1]):.4f}")
    print("\n--- Max Joint Tracking Error ---")
    for index, joint_name in enumerate(joint_names):
        print(f"{index:02d} {joint_name}: {float(max_abs_joint_error[index]):.5f} rad")
    print("\n--- Max Action Magnitudes ---")
    for index, joint_name in enumerate(joint_names):
        print(
            f"{index:02d} {joint_name}: "
            f"policy={float(max_abs_policy_action[index]):.4f}, "
            f"probe={float(max_abs_probe_action[index]):.4f}, "
            f"final={float(max_abs_final_action[index]):.4f}"
        )
    print("\n--- Max Applied Torque ---")
    for index, joint_name in enumerate(joint_names):
        print(f"{index:02d} {joint_name}: {float(max_abs_torque[index]):.5f}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
