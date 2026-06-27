"""Example launcher for the manager-based A2 walking config.

The key idea is that there is no custom ``A2WalkingEnv`` subclass here.
Manager-based tasks usually instantiate Isaac Lab's generic
``ManagerBasedRLEnv`` and pass it a config that contains the scene, actions,
observations, rewards, terminations, commands, and events.

Run from the repository root with Isaac Lab's Python
launcher, for example:

    <ISAACLAB_DIR>/isaaclab.sh -p examples/manager_based_a2/env.py --num_envs 16
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Run the example manager-based A2 walking environment.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel A2 environments.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

from isaaclab.envs import ManagerBasedRLEnv

try:
    from .env_cfg import A2ManagerBasedWalkingEnvCfg
except ImportError:
    from env_cfg import A2ManagerBasedWalkingEnvCfg


def main() -> None:
    env_cfg = A2ManagerBasedWalkingEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    env = ManagerBasedRLEnv(cfg=env_cfg)

    count = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            if count % 300 == 0:
                count = 0
                env.reset()
                print("[INFO] Resetting manager-based A2 example.")

            actions = torch.zeros_like(env.action_manager.action)
            obs, rew, terminated, truncated, info = env.step(actions)

            if count % 60 == 0:
                print(
                    "[Env 0] reward=",
                    float(rew[0]),
                    "obs_dim=",
                    obs["policy"].shape[-1],
                    "terminated=",
                    bool(terminated[0]),
                    "truncated=",
                    bool(truncated[0]),
                )

            count += 1

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
