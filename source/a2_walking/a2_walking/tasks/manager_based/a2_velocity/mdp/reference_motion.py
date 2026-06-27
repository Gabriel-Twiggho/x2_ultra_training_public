"""Reference-motion helpers for X2/A2 walking imitation.

The reference state is intentionally stored on the environment object. A reset
event samples the per-environment phase, then observations and rewards read the
same phase so they agree about the current reference frame.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from isaaclab.managers import SceneEntityCfg


DEFAULT_CLIP_NAME = "x2_walk_reference"
# New reference-bag workflow:
# 1. Convert the rosbag to fixed-rate CSVs with convert_rosbag_to_reference.py.
# 2. Use the exported time.csv/metadata rate for DEFAULT_RATE_HZ. The current
#    pipeline resamples to 50 Hz, matching the 0.02 s IsaacLab policy step.
# 3. Inspect base_footprint.csv and a quick playback/plot to choose a clean
#    walking window: start after operator settle/standing, end before stopping,
#    turning, stumbling, or tracking dropouts. These become START/END frames.
# 4. Set DEFAULT_FORWARD_VELOCITY to the mean or median vx over that window.
#    For straight-walk training, keep command y/yaw at zero even if the bag has
#    small lateral/yaw drift. A cleaner straight bag is better than rewarding
#    the policy for copying a veering recording.
# 5. Mirror the chosen clip name, start/end frames, rate, and forward velocity
#    in reference_imitation_env_cfg.py, which owns the active training task.
DEFAULT_START_FRAME = 180
DEFAULT_END_FRAME = 395
DEFAULT_RATE_HZ = 50.0
DEFAULT_FORWARD_VELOCITY = 0.83
REFERENCE_FILES = {
    "leg": ("hal_leg_state_position.csv", "hal_leg_state_velocity.csv"),
    "full": ("hal_full_state_position.csv", "hal_full_state_velocity.csv"),
}


@dataclass
class ReferenceMotion:
    """Torch tensors for one loaded reference-motion window."""

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    base_velocity: torch.Tensor
    start_frame: int
    end_frame: int
    rate_hz: float

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])


_REFERENCE_CACHE: dict[tuple[str, str, int, int, str, str], ReferenceMotion] = {}


def default_reference_dir() -> Path:
    """Find the repo-local default reference clip directory."""

    for parent in Path(__file__).resolve().parents:
        candidate = parent / "reference_data" / DEFAULT_CLIP_NAME
        if candidate.exists():
            return candidate
    return Path.cwd() / "reference_data" / DEFAULT_CLIP_NAME


def _load_csv_columns(path: Path, columns: list[str]) -> list[list[float]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing reference file: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = [name for name in columns if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        return [[float(row[name]) for name in columns] for row in reader]


def _reference_dir_key(reference_dir: str | Path | None) -> Path:
    return Path(reference_dir).expanduser().resolve() if reference_dir is not None else default_reference_dir().resolve()


def get_reference_motion(
    env: Any,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
) -> ReferenceMotion:
    """Load and cache the reference tensors on the current environment device."""

    if joint_names is None:
        raise ValueError("joint_names must be provided so the reference can be ordered like the policy joints.")
    if reference_kind not in REFERENCE_FILES:
        raise ValueError(f"Unknown reference_kind={reference_kind!r}. Expected one of {sorted(REFERENCE_FILES)}.")
    joint_names = list(joint_names)
    reference_path = _reference_dir_key(reference_dir)
    cache_key = (
        str(reference_path),
        str(reference_kind),
        int(start_frame),
        int(end_frame),
        ",".join(joint_names),
        str(env.device),
    )
    if cache_key in _REFERENCE_CACHE:
        return _REFERENCE_CACHE[cache_key]
    position_file, velocity_file = REFERENCE_FILES[reference_kind]
    joint_pos_rows = _load_csv_columns(reference_path / position_file, joint_names)
    joint_vel_rows = _load_csv_columns(reference_path / velocity_file, joint_names)
    base_rows = _load_csv_columns(reference_path / "base_footprint.csv", ["vx", "vy", "wz"])

    total_rows = min(len(joint_pos_rows), len(joint_vel_rows), len(base_rows))
    start = max(0, min(int(start_frame), total_rows - 2))
    end = max(start + 2, min(int(end_frame), total_rows))

    device = torch.device(env.device)
    motion = ReferenceMotion(
        joint_pos=torch.tensor(joint_pos_rows[start:end], dtype=torch.float32, device=device),
        joint_vel=torch.tensor(joint_vel_rows[start:end], dtype=torch.float32, device=device),
        base_velocity=torch.tensor(base_rows[start:end], dtype=torch.float32, device=device),
        start_frame=start,
        end_frame=end,
        rate_hz=float(rate_hz),
    )
    _REFERENCE_CACHE[cache_key] = motion
    return motion


def _ensure_phase_buffer(env: Any, num_frames: int) -> torch.Tensor:
    buffer = getattr(env, "_a2_reference_phase", None)
    if buffer is None or buffer.shape[0] != env.num_envs or buffer.device != torch.device(env.device):
        buffer = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        setattr(env, "_a2_reference_phase", buffer)
    return buffer.clamp_(0, max(num_frames - 1, 0))


def _frame_ids(env: Any, motion: ReferenceMotion) -> torch.Tensor:
    phase = _ensure_phase_buffer(env, motion.num_frames)
    return (phase + env.episode_length_buf.to(dtype=torch.long, device=phase.device)) % motion.num_frames


def _reference_joint_ids(asset: Any, asset_cfg: SceneEntityCfg) -> list[int] | slice:
    if asset_cfg.joint_ids != slice(None):
        return asset_cfg.joint_ids
    return slice(None)


def reset_to_reference(
    env: Any,
    env_ids: torch.Tensor,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    randomize_phase: bool = True,
    root_lin_vel_x: float = DEFAULT_FORWARD_VELOCITY,
) -> None:
    """Reset selected environments onto a sampled reference walking frame."""

    if len(env_ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    motion = get_reference_motion(env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names)
    phase = _ensure_phase_buffer(env, motion.num_frames)
    if randomize_phase:
        phase[env_ids] = torch.randint(0, motion.num_frames, (len(env_ids),), device=env.device)
    else:
        phase[env_ids] = 0

    frame_ids = phase[env_ids]
    joint_ids = _reference_joint_ids(asset, asset_cfg)
    joint_pos = motion.joint_pos[frame_ids]
    joint_vel = motion.joint_vel[frame_ids]

    asset.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=joint_ids, env_ids=env_ids)

    if root_lin_vel_x is not None:
        root_vel = asset.data.default_root_state[env_ids, 7:13].clone()
        root_vel[:, 0] = float(root_lin_vel_x)
        root_vel[:, 1:] = 0.0
        asset.write_root_velocity_to_sim(root_vel, env_ids=env_ids)


def reference_phase(
    env: Any,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Return current reference phase as ``[sin(phase), cos(phase)]``."""

    motion = get_reference_motion(env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names)
    frame_ids = _frame_ids(env, motion)
    phase = 2.0 * math.pi * frame_ids.to(torch.float32) / float(motion.num_frames)
    return torch.stack((torch.sin(phase), torch.cos(phase)), dim=-1)


def reference_joint_pos_rel(
    env: Any,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return reference joint positions relative to IsaacLab defaults."""

    asset = env.scene[asset_cfg.name]
    motion = get_reference_motion(env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names)
    frame_ids = _frame_ids(env, motion)
    joint_ids = _reference_joint_ids(asset, asset_cfg)
    return motion.joint_pos[frame_ids] - asset.data.default_joint_pos[:, joint_ids]


def reference_joint_vel(
    env: Any,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Return current reference joint velocities."""

    motion = get_reference_motion(env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names)
    return motion.joint_vel[_frame_ids(env, motion)]


def reference_base_velocity(
    env: Any,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Return reference ``vx, vy, wz`` from the recorded footprint odom."""

    motion = get_reference_motion(env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names)
    return motion.base_velocity[_frame_ids(env, motion)]


def _joint_error_mean_square(
    actual: torch.Tensor, reference: torch.Tensor, joint_weights: list[float] | tuple[float, ...] | None
) -> torch.Tensor:
    error = torch.square(actual - reference)
    if joint_weights is None:
        return torch.mean(error, dim=1)
    weights = torch.tensor(joint_weights, dtype=error.dtype, device=error.device).unsqueeze(0)
    return torch.sum(error * weights, dim=1) / torch.clamp(torch.sum(weights), min=1.0e-6)


def track_reference_joint_pos_exp(
    env: Any,
    std: float,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
    joint_weights: list[float] | tuple[float, ...] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking the current reference joint positions."""

    asset = env.scene[asset_cfg.name]
    motion = get_reference_motion(env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names)
    frame_ids = _frame_ids(env, motion)
    joint_ids = _reference_joint_ids(asset, asset_cfg)
    error = _joint_error_mean_square(asset.data.joint_pos[:, joint_ids], motion.joint_pos[frame_ids], joint_weights)
    return torch.exp(-error / (float(std) ** 2))


def track_reference_joint_vel_exp(
    env: Any,
    std: float,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
    joint_weights: list[float] | tuple[float, ...] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking the current reference joint velocities."""

    asset = env.scene[asset_cfg.name]
    motion = get_reference_motion(env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names)
    frame_ids = _frame_ids(env, motion)
    joint_ids = _reference_joint_ids(asset, asset_cfg)
    error = _joint_error_mean_square(asset.data.joint_vel[:, joint_ids], motion.joint_vel[frame_ids], joint_weights)
    return torch.exp(-error / (float(std) ** 2))


def biped_anti_phase_contact_exp(
    env: Any,
    std: float,
    max_err: float,
    velocity_threshold: float,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward left/right foot contact timing being out of phase.

    This is the two-foot version of gait timing rewards used for quadrupeds:
    one foot's contact duration should look like the other foot's air duration.
    """

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    if len(sensor_cfg.body_ids) != 2:
        raise ValueError("biped_anti_phase_contact_exp expects exactly two foot body ids.")

    left_id, right_id = sensor_cfg.body_ids
    air_time = contact_sensor.data.current_air_time
    contact_time = contact_sensor.data.current_contact_time

    se_left = torch.square(air_time[:, left_id] - contact_time[:, right_id])
    se_right = torch.square(contact_time[:, left_id] - air_time[:, right_id])
    error = torch.clamp(se_left, max=max_err**2) + torch.clamp(se_right, max=max_err**2)
    reward = torch.exp(-error / float(std))

    command_speed = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    body_speed = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    return torch.where(torch.logical_or(command_speed > 0.1, body_speed > velocity_threshold), reward, 0.0)


def contralateral_shoulder_pitch_reference_exp(
    env: Any,
    std: float,
    amplitude: float,
    reference_dir: str | Path | None = None,
    reference_kind: str = "leg",
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    rate_hz: float = DEFAULT_RATE_HZ,
    joint_names: list[str] | tuple[str, ...] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
    ),
) -> torch.Tensor:
    """Reward a small natural shoulder swing from the opposite leg phase.

    The target is intentionally tiny and generated from leg reference phase
    rather than recorded arm motion, so arms add rhythm without becoming the
    primary balance strategy.
    """

    if joint_names is None:
        raise ValueError("joint_names must include the leg joints.")
    joint_names = list(joint_names)
    left_hip_index = joint_names.index("left_hip_pitch_joint")
    right_hip_index = joint_names.index("right_hip_pitch_joint")

    asset = env.scene[asset_cfg.name]
    motion = get_reference_motion(
        env, reference_dir, reference_kind, start_frame, end_frame, rate_hz, joint_names
    )
    frame_ids = _frame_ids(env, motion)
    joint_ids = _reference_joint_ids(asset, asset_cfg)

    left_hip = motion.joint_pos[:, left_hip_index]
    right_hip = motion.joint_pos[:, right_hip_index]
    left_signal = left_hip - torch.mean(left_hip)
    right_signal = right_hip - torch.mean(right_hip)
    normalizer = torch.clamp(torch.max(torch.abs(torch.cat((left_signal, right_signal)))), min=1.0e-6)
    left_signal = left_signal[frame_ids] / normalizer
    right_signal = right_signal[frame_ids] / normalizer

    default_shoulders = asset.data.default_joint_pos[:, joint_ids]
    target = default_shoulders.clone()
    target[:, 0] = default_shoulders[:, 0] + float(amplitude) * right_signal
    target[:, 1] = default_shoulders[:, 1] + float(amplitude) * left_signal

    error = torch.mean(torch.square(asset.data.joint_pos[:, joint_ids] - target), dim=1)
    return torch.exp(-error / (float(std) ** 2))
