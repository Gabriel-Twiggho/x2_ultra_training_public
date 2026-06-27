"""Debug check for A2/X2 environment tensor shapes.

Run from the project root:

    <ISAACLAB_DIR>/isaaclab.sh -p scripts/debug/env_shape_check.py \
        --task A2-Walking-Direct-v0 --num_envs 4 --steps 5 --disable_fabric
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Create the A2/X2 env and print key tensor shapes.")
parser.add_argument("--task", type=str, default="A2-Walking-Direct-v0", help="Gym task id.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel environments.")
parser.add_argument("--steps", type=int, default=5, help="Number of zero-action steps to run.")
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


def _shape(value) -> tuple[int, ...] | str:
    return tuple(value.shape) if hasattr(value, "shape") else type(value).__name__


def _print_observations(obs: dict) -> None:
    print("\n--- Observations ---")
    for key, value in obs.items():
        print(f"{key}: shape={_shape(value)}, dtype={getattr(value, 'dtype', 'n/a')}")


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )

    print("\n=== Environment Shape Check ===")
    print(f"task: {args_cli.task}")
    print(f"num_envs: {env_cfg.scene.num_envs}")
    print(f"sim.dt: {env_cfg.sim.dt}")
    print(f"decimation: {env_cfg.decimation}")
    print(f"env step dt: {env_cfg.sim.dt * env_cfg.decimation}")
    print(f"clone_in_fabric: {env_cfg.scene.clone_in_fabric}")
    print(f"configured action_space: {env_cfg.action_space}")
    print(f"configured observation_space: {env_cfg.observation_space}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped

    print("\n--- Gym Spaces ---")
    print(f"observation_space: {env.observation_space}")
    print(f"action_space: {env.action_space}")
    print(f"action_space.shape: {env.action_space.shape}")

    print("\n--- Resolved Robot Joints ---")
    leg_joint_ids, leg_joint_names = unwrapped.robot.find_joints(unwrapped.cfg.leg_joint_names)
    print(f"leg_joint_ids: {leg_joint_ids}")
    print(f"leg_joint_names: {leg_joint_names}")
    print(f"robot joint count: {len(unwrapped.robot.data.joint_names)}")

    reset_out = env.reset()
    obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    _print_observations(obs)

    expected_policy_shape = (args_cli.num_envs, env_cfg.observation_space)
    actual_policy_shape = tuple(obs["policy"].shape)
    print(f"\nexpected policy obs shape: {expected_policy_shape}")
    print(f"actual policy obs shape:   {actual_policy_shape}")
    if actual_policy_shape != expected_policy_shape:
        raise RuntimeError("Policy observation shape does not match env_cfg.observation_space.")

    actions = torch.zeros(env.action_space.shape, device=unwrapped.device)
    print(f"\nzero action shape: {tuple(actions.shape)}")

    for step in range(args_cli.steps):
        obs, reward, terminated, truncated, info = env.step(actions)
        root_height = unwrapped.robot.data.root_pos_w[:, 2]
        print(
            f"step={step:02d} "
            f"reward_shape={tuple(reward.shape)} "
            f"reward0={float(reward[0]): .4f} "
            f"terminated={int(terminated.sum())} "
            f"truncated={int(truncated.sum())} "
            f"root_height0={float(root_height[0]): .4f}"
        )

    env.close()
    print("\nPASS: environment produced expected tensor shapes and stepped successfully.")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
