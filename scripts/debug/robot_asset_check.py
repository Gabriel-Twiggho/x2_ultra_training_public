"""Debug check for the A2/X2 robot asset config and USD.

Run from the project root:

    <ISAACLAB_DIR>/isaaclab.sh -p scripts/debug/robot_asset_check.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Check the A2/X2 robot ArticulationCfg and USD.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


from pxr import Usd, UsdPhysics

from a2_walking.robots.a2 import A2_CFG
from a2_walking.tasks.direct.a2_walking.a2_walking_env_cfg import A2WalkingEnvCfg


def main() -> None:
    env_cfg = A2WalkingEnvCfg()
    usd_path = Path(A2_CFG.spawn.usd_path).expanduser()
    print("\n=== Robot Asset Check ===")
    print(f"USD path: {usd_path}")
    print(f"USD exists: {usd_path.exists()}")
    if usd_path.exists():
        print(f"USD size: {usd_path.stat().st_size / 1024:.1f} KiB")

    print("\n--- Configured Leg Joints ---")
    for index, joint_name in enumerate(env_cfg.leg_joint_names):
        print(f"{index:02d}: {joint_name}")

    print("\n--- Init-State Joints ---")
    init_joint_names = list(A2_CFG.init_state.joint_pos.keys())
    print(f"count: {len(init_joint_names)}")
    for joint_name in init_joint_names:
        print(f"- {joint_name}")

    print("\n--- Actuator Groups ---")
    for group_name, actuator_cfg in A2_CFG.actuators.items():
        print(f"{group_name}:")
        for expr in actuator_cfg.joint_names_expr:
            print(f"  - {expr}")

    if not usd_path.exists():
        raise FileNotFoundError(f"Configured USD does not exist: {usd_path}")

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Could not open USD stage: {usd_path}")

    default_prim = stage.GetDefaultPrim()
    root_prims = list(stage.GetPseudoRoot().GetChildren())
    articulation_roots = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]

    print("\n--- USD Stage ---")
    print(f"default prim: {default_prim.GetPath() if default_prim else None}")
    print(f"root prims: {[prim.GetPath().pathString for prim in root_prims]}")
    print(f"articulation roots: {[prim.GetPath().pathString for prim in articulation_roots]}")

    if not default_prim:
        raise RuntimeError("USD has no default prim. Isaac Lab should reference a robot default prim.")
    if not default_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError(
            f"Default prim {default_prim.GetPath()} is not an ArticulationRoot. "
            "Apply Articulation Root API to the default robot prim."
        )

    usd_prim_names = {prim.GetName() for prim in stage.Traverse()}
    missing_leg_joints = [name for name in env_cfg.leg_joint_names if name not in usd_prim_names]
    missing_init_joints = [name for name in init_joint_names if name not in usd_prim_names]

    print("\n--- USD Joint Name Presence ---")
    print(f"missing leg joints: {missing_leg_joints or 'none'}")
    print(f"missing init-state joints: {missing_init_joints or 'none'}")

    if missing_leg_joints:
        raise RuntimeError("Some configured leg joints were not found as prim names in the USD.")

    print("\nPASS: robot config and USD look consistent enough for Isaac Lab loading.")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
