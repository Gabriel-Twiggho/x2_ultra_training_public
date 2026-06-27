# X2 Ultra Walking Training

Isaac Lab project code for experimenting with walking-gait training on an
Agibot/X2-style humanoid. This repository keeps the training environments,
reward terms, reference-imitation utilities, and debug scripts, but does not
include lab recordings, robot assets, checkpoints, or exported policies.

## What Is Included

- Isaac Lab extension package under `source/a2_walking`
- direct and manager-based A2/X2 walking task configs
- RSL-RL train/play launch scripts
- reference-imitation reward and observation helpers
- ROS 2 bag to fixed-rate CSV reference conversion script
- debug probes for asset loading, standing, reference playback, and action signs

## What Is Not Included

- robot USD/URDF/mesh assets
- real robot walking recordings
- generated `reference_data/` clips
- RSL-RL run logs, TensorBoard files, checkpoints, videos, and ONNX exports

Those files are intentionally excluded so this public repo only contains the
code needed to reproduce the workflow with your own assets and data.

## Required Local Paths

Set these environment variables before launching Isaac Lab:

```bash
export X2_ULTRA_USD_PATH=/absolute/path/to/your/X2Ultra_Isaaclab.usd
export X2_ULTRA_REFERENCE_DIR=/absolute/path/to/reference_data/x2_walk_reference
```

`X2_ULTRA_POLISH_REFERENCE_DIR` can be set separately when using the straight
polish task. If it is not set, the polish task falls back to
`X2_ULTRA_REFERENCE_DIR`.

## Installation

Install Isaac Lab first by following the official Isaac Lab installation guide.
Then install this extension in editable mode with the Python environment used by
Isaac Lab:

```bash
python -m pip install -e source/a2_walking
```

List registered tasks:

```bash
python scripts/list_envs.py --keyword A2-
```

Run a simple random-agent smoke test:

```bash
python scripts/random_agent.py --task A2-Velocity-Flat-Manager-Play-v0 --num_envs 16
```

## Reference Data

Reference-imitation tasks expect a directory containing CSV files such as:

- `hal_leg_state_position.csv`
- `hal_leg_state_velocity.csv`
- `hal_full_state_position.csv`
- `hal_full_state_velocity.csv`
- `base_footprint.csv`

If you have permission to use your own ROS 2 bag, convert it with:

```bash
python scripts/data/convert_rosbag_to_reference.py \
  /absolute/path/to/rosbag \
  -o reference_data/x2_walk_reference \
  --rate 50 \
  --force \
  --notes "reference walking clip"
```

The `reference_data/` directory is ignored by git by default.

## Training

Example manager-based training run:

```bash
python scripts/rsl_rl/train.py --task A2-Reference-Imitation-Manager-v0 --num_envs 4096
```

Example playback:

```bash
python scripts/rsl_rl/play.py --task A2-Reference-Imitation-Manager-Play-v0 --num_envs 16
```

## Debugging

Check the robot asset and articulation:

```bash
python scripts/debug/robot_asset_check.py
```

Hold a standing pose:

```bash
python scripts/debug/x2_stand_probe.py --pose a2 --real_time --disable_fabric
```

Play a local reference clip:

```bash
python scripts/debug/reference_playback.py \
  --task A2-Velocity-Flat-Manager-Play-v0 \
  --mode raw-pd \
  --real_time
```

## Publishing Notes

This public tree was sanitized to omit lab-specific data and generated
artifacts. Before publishing broadly, confirm the top-level license you want to
apply to your own contributions and ensure you have redistribution rights for
any robot assets or reference clips you add locally.
