#!/usr/bin/env python3
"""Convert X2 ROS 2 walking bags into fixed-rate IsaacLab reference clips.

The output layout is intentionally simple:

    joint_pos.csv
    joint_vel.csv
    leg_joint_pos.csv
    leg_joint_vel.csv
    base_footprint.csv
    cmd_vel.csv
    time.csv
    metadata.yaml

The required motion CSVs contain only data columns. Timing is represented by
``metadata.yaml`` and the optional ``time.csv`` helper.

Steps:
Phase 1: record a ROS 2 bag

source /opt/ros/humble/setup.bash
source <AIMDK_WORKSPACE>/install/setup.bash

ros2 bag record \
  /footprint_odom \
  /joint_states \
  /aima/hal/joint/leg/state \
  /aima/hal/joint/leg/command \
  /aima/hal/joint/waist/state \
  /aima/hal/joint/waist/command \
  /aima/hal/joint/arm/state \
  /aima/hal/joint/arm/command \
  /aima/hal/joint/head/state \
  /aima/hal/joint/head/command \
  -o <OUTPUT_BAG_DIR>

check it saved with -> ros2 bag info <OUTPUT_BAG_DIR>

Phase 2: Convert Bag To CSV Dataset

cd <THIS_REPOSITORY>

source /opt/ros/humble/setup.bash
source <AIMDK_WORKSPACE>/install/setup.bash

python3 scripts/data/convert_rosbag_to_reference.py \
  <OUTPUT_BAG_DIR> \
  -o reference_data/x2_walk_reference \
  --force \
  --rate 50 \
  --notes "reference walking clip"

csv output -> reference_data/x2_walk_reference

Phase 3: Static Validation Before Walking

TERM=xterm <ISAACLAB_DIR>/isaaclab.sh -p scripts/debug/reference_playback.py \
  --task A2-Velocity-Flat-Manager-Play-v0 \
  --mode raw-pd \
  --control_scope legs \
  --settle_pose reference \
  --disable_resets \
  --real_time \
  --disable_fabric
Then action-space playback, which checks clipping:

bash

TERM=xterm <ISAACLAB_DIR>/isaaclab.sh -p scripts/debug/reference_playback.py \
  --task A2-Velocity-Flat-Manager-Play-v0 \
  --mode action \
  --max_frames 500 \
  --log_interval 25 \
  --disable_resets \
  --real_time \
  --disable_fabric

more details on onenote -> rosbag
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# Mirrors the current IsaacLab A2/X2 default-pose ordering in
# source/a2_walking/a2_walking/robots/a2.py. The 12 leg joints are also the
# current policy action order.
DEFAULT_FULL_JOINT_NAMES: list[str] = [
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
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "head_yaw_joint",
    "head_pitch_joint",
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
]

LEG_JOINT_NAMES: list[str] = DEFAULT_FULL_JOINT_NAMES[:12]
WAIST_JOINT_NAMES: list[str] = DEFAULT_FULL_JOINT_NAMES[12:15]
HEAD_JOINT_NAMES: list[str] = DEFAULT_FULL_JOINT_NAMES[15:17]
ARM_JOINT_NAMES: list[str] = DEFAULT_FULL_JOINT_NAMES[17:]

HAL_JOINT_GROUPS: dict[str, list[str]] = {
    "leg": LEG_JOINT_NAMES,
    "waist": WAIST_JOINT_NAMES,
    "head": HEAD_JOINT_NAMES,
    "arm": ARM_JOINT_NAMES,
}

HAL_STATE_TOPICS: dict[str, str] = {
    "leg": "/aima/hal/joint/leg/state",
    "waist": "/aima/hal/joint/waist/state",
    "head": "/aima/hal/joint/head/state",
    "arm": "/aima/hal/joint/arm/state",
}

HAL_COMMAND_TOPICS: dict[str, str] = {
    "leg": "/aima/hal/joint/leg/command",
    "waist": "/aima/hal/joint/waist/command",
    "head": "/aima/hal/joint/head/command",
    "arm": "/aima/hal/joint/arm/command",
}

DEFAULT_ODOM_TOPIC_CANDIDATES = ["/footprint_odom", "/odom"]
DEFAULT_CMD_TOPIC_CANDIDATES = ["/aima/mc/locomotion/velocity", "/cmd_vel"]


class ConversionError(RuntimeError):
    """Raised when the bag cannot be converted into a clean reference clip."""


@dataclass
class BagData:
    joint_times: np.ndarray
    joint_pos: np.ndarray
    odom_times: np.ndarray
    odom_values: np.ndarray
    cmd_times: np.ndarray
    cmd_values: np.ndarray
    skipped_joint_samples: int
    topic_types: dict[str, str]


@dataclass
class ResolvedTopics:
    joint: str
    odom: str
    cmd: str


@dataclass
class NamedSeries:
    times: np.ndarray
    values: dict[str, np.ndarray]
    columns: list[str]
    topic: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an X2 ROS 2 bag into fixed-rate IsaacLab reference CSVs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("bag", type=Path, help="ROS 2 bag directory, or storage URI accepted by rosbag2_py.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output clip directory.")
    parser.add_argument("--rate", type=float, default=50.0, help="Output sample rate in Hz.")
    parser.add_argument("--joint-topic", default="/joint_states", help="sensor_msgs/JointState topic.")
    parser.add_argument(
        "--odom-topic",
        default=None,
        help="Odometry topic. Defaults to /footprint_odom, then /odom if present.",
    )
    parser.add_argument(
        "--cmd-topic",
        default=None,
        help="Command velocity topic. Defaults to AIMDK velocity topic, then /cmd_vel if present.",
    )
    parser.add_argument(
        "--cmd-mode",
        choices=["auto", "hold", "linear"],
        default="auto",
        help="How to align command velocity onto the 50 Hz timeline.",
    )
    parser.add_argument(
        "--time-source",
        choices=["bag", "header", "auto"],
        default="bag",
        help="Timestamp source. Bag time is usually safest for mixed ROS/custom messages.",
    )
    parser.add_argument("--start", type=float, default=0.0, help="Clip start in seconds after common topic start.")
    parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="Clip end in seconds after common topic start. Omit to use the full common span.",
    )
    parser.add_argument("--storage-id", default="", help="rosbag2 storage id. Empty lets ROS infer from metadata.")
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Moving-average window, in output frames, before recomputing joint velocity. Use 1 to disable.",
    )
    parser.add_argument(
        "--max-source-gap",
        type=float,
        default=0.25,
        help="Reject joint/odom clips with a source sample gap larger than this many seconds.",
    )
    parser.add_argument(
        "--max-cmd-gap",
        type=float,
        default=1.0,
        help="Reject command clips with a command gap larger than this many seconds.",
    )
    parser.add_argument(
        "--max-joint-step-rad",
        type=float,
        default=0.6,
        help="Reject source joint samples with a single-frame position jump above this threshold.",
    )
    parser.add_argument(
        "--max-joint-speed-rad-s",
        type=float,
        default=35.0,
        help="Reject source joint samples whose implied speed exceeds this threshold.",
    )
    parser.add_argument(
        "--full-joint-order-file",
        type=Path,
        default=None,
        help="Optional text file with one full-body joint name per line. Defaults to the current A2/X2 order.",
    )
    parser.add_argument(
        "--allow-incomplete-joint-samples",
        action="store_true",
        help="Allow /joint_states messages that are missing required joints if complete samples still cover the clip.",
    )
    parser.add_argument("--notes", default="", help="Free-form note copied into metadata.yaml.")
    parser.add_argument("--force", action="store_true", help="Allow writing into a non-empty output directory.")
    return parser.parse_args()


def import_rosbag_modules() -> tuple[Any, Any, Any]:
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as exc:
        raise ConversionError(
            "ROS 2 bag Python modules are not importable. Source your ROS 2 and AIMDK workspaces first, for example:\n"
            "  source /opt/ros/humble/setup.bash\n"
            "  source <AIMDK_WORKSPACE>/install/setup.bash"
        ) from exc
    return rosbag2_py, deserialize_message, get_message


def load_joint_order(path: Path | None) -> list[str]:
    if path is None:
        return list(DEFAULT_FULL_JOINT_NAMES)
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    names = [name for name in names if name and not name.startswith("#")]
    if len(set(names)) != len(names):
        raise ConversionError(f"Joint order file contains duplicates: {path}")
    missing_legs = [name for name in LEG_JOINT_NAMES if name not in names]
    if missing_legs:
        raise ConversionError(f"Joint order file is missing policy leg joints: {missing_legs}")
    return names


def stamp_to_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def message_time_seconds(msg: Any, bag_time_ns: int, mode: str) -> float:
    bag_time_s = float(bag_time_ns) * 1e-9
    if mode == "bag":
        return bag_time_s
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        if mode == "header":
            raise ConversionError(f"Message type {type(msg).__name__} does not have a header stamp.")
        return bag_time_s
    header_time_s = stamp_to_seconds(stamp)
    if mode == "header":
        return header_time_s
    if header_time_s == 0.0:
        return bag_time_s
    return header_time_s


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def parse_odom(msg: Any) -> np.ndarray:
    pose = msg.pose.pose
    twist = msg.twist.twist
    q = pose.orientation
    yaw = yaw_from_quaternion(float(q.x), float(q.y), float(q.z), float(q.w))
    return np.array(
        [
            float(pose.position.x),
            float(pose.position.y),
            yaw,
            float(twist.linear.x),
            float(twist.linear.y),
            float(twist.angular.z),
        ],
        dtype=np.float64,
    )


def parse_command_velocity(msg: Any) -> np.ndarray:
    if all(hasattr(msg, name) for name in ("forward_velocity", "lateral_velocity", "angular_velocity")):
        return np.array(
            [float(msg.forward_velocity), float(msg.lateral_velocity), float(msg.angular_velocity)],
            dtype=np.float64,
        )

    if hasattr(msg, "linear") and hasattr(msg, "angular"):
        return np.array([float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)], dtype=np.float64)

    if hasattr(msg, "twist"):
        twist = msg.twist
        if hasattr(twist, "twist"):
            twist = twist.twist
        if hasattr(twist, "linear") and hasattr(twist, "angular"):
            return np.array([float(twist.linear.x), float(twist.linear.y), float(twist.angular.z)], dtype=np.float64)

    raise ConversionError(
        f"Unsupported command velocity message type {type(msg).__name__}. "
        "Expected AIMDK McLocomotionVelocity, geometry_msgs/Twist, or TwistStamped-like fields."
    )


def resolve_topic(
    requested: str | None,
    candidates: list[str],
    topic_types: dict[str, str],
    label: str,
) -> str:
    if requested is not None:
        if requested not in topic_types:
            available = ", ".join(sorted(topic_types))
            raise ConversionError(f"{label} topic {requested!r} was not found. Available topics: {available}")
        return requested
    for candidate in candidates:
        if candidate in topic_types:
            return candidate
    available = ", ".join(sorted(topic_types))
    raise ConversionError(
        f"Could not auto-detect {label} topic from candidates {candidates}. Available topics: {available}"
    )


def read_bag(args: argparse.Namespace, full_joint_names: list[str]) -> tuple[BagData, ResolvedTopics]:
    rosbag2_py, deserialize_message, get_message = import_rosbag_modules()

    storage_options = rosbag2_py.StorageOptions(uri=str(args.bag), storage_id=args.storage_id)
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    topics = ResolvedTopics(
        joint=resolve_topic(args.joint_topic, [args.joint_topic], topic_types, "joint state"),
        odom=resolve_topic(args.odom_topic, DEFAULT_ODOM_TOPIC_CANDIDATES, topic_types, "footprint odom"),
        cmd=resolve_topic(args.cmd_topic, DEFAULT_CMD_TOPIC_CANDIDATES, topic_types, "command velocity"),
    )
    message_types = {
        topics.joint: get_message(topic_types[topics.joint]),
        topics.odom: get_message(topic_types[topics.odom]),
        topics.cmd: get_message(topic_types[topics.cmd]),
    }

    joint_times: list[float] = []
    joint_values: list[np.ndarray] = []
    odom_times: list[float] = []
    odom_values: list[np.ndarray] = []
    cmd_times: list[float] = []
    cmd_values: list[np.ndarray] = []
    skipped_joint_samples = 0

    joint_index_names = list(full_joint_names)
    while reader.has_next():
        topic, serialized_data, bag_time_ns = reader.read_next()
        if topic not in message_types:
            continue
        msg = deserialize_message(serialized_data, message_types[topic])
        msg_time = message_time_seconds(msg, bag_time_ns, args.time_source)

        if topic == topics.joint:
            name_to_index = {name: idx for idx, name in enumerate(msg.name)}
            if any(name not in name_to_index for name in joint_index_names):
                skipped_joint_samples += 1
                continue
            positions = np.array(
                [float(msg.position[name_to_index[name]]) for name in joint_index_names],
                dtype=np.float64,
            )
            joint_times.append(msg_time)
            joint_values.append(positions)
        elif topic == topics.odom:
            odom_times.append(msg_time)
            odom_values.append(parse_odom(msg))
        elif topic == topics.cmd:
            cmd_times.append(msg_time)
            cmd_values.append(parse_command_velocity(msg))

    return (
        BagData(
            joint_times=as_arrays("joint states", joint_times, joint_values)[0],
            joint_pos=as_arrays("joint states", joint_times, joint_values)[1],
            odom_times=as_arrays("footprint odom", odom_times, odom_values)[0],
            odom_values=as_arrays("footprint odom", odom_times, odom_values)[1],
            cmd_times=as_arrays("command velocity", cmd_times, cmd_values)[0],
            cmd_values=as_arrays("command velocity", cmd_times, cmd_values)[1],
            skipped_joint_samples=skipped_joint_samples,
            topic_types=topic_types,
        ),
        topics,
    )


def as_arrays(name: str, times: list[float], values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if len(times) < 2:
        raise ConversionError(f"Need at least two complete {name} samples, found {len(times)}.")
    time_arr = np.asarray(times, dtype=np.float64)
    value_arr = np.vstack(values).astype(np.float64)
    if not np.all(np.isfinite(time_arr)) or not np.all(np.isfinite(value_arr)):
        raise ConversionError(f"{name} contains NaN or Inf values.")

    order = np.argsort(time_arr)
    time_arr = time_arr[order]
    value_arr = value_arr[order]

    keep = np.ones(len(time_arr), dtype=bool)
    keep[1:] = np.diff(time_arr) > 1e-9
    return time_arr[keep], value_arr[keep]


def trim_with_neighbors(times: np.ndarray, values: np.ndarray, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    left = max(int(np.searchsorted(times, start, side="right")) - 1, 0)
    right = min(int(np.searchsorted(times, end, side="left")) + 1, len(times) - 1)
    if left >= right:
        raise ConversionError("Selected clip window is not covered by enough source samples.")
    return times[left : right + 1], values[left : right + 1]


def validate_gaps(name: str, times: np.ndarray, max_gap_s: float) -> None:
    gaps = np.diff(times)
    if len(gaps) == 0:
        raise ConversionError(f"{name} has too few samples after trimming.")
    if np.any(gaps <= 0.0):
        raise ConversionError(f"{name} timestamps are not strictly increasing.")
    largest = float(np.max(gaps))
    if largest > max_gap_s:
        index = int(np.argmax(gaps))
        raise ConversionError(
            f"{name} has a timestamp gap of {largest:.3f}s between "
            f"{times[index]:.6f}s and {times[index + 1]:.6f}s; max allowed is {max_gap_s:.3f}s."
        )


def validate_joint_dropouts(
    times: np.ndarray,
    joint_pos: np.ndarray,
    joint_names: list[str],
    max_step_rad: float,
    max_speed_rad_s: float,
) -> None:
    steps = np.abs(np.diff(joint_pos, axis=0))
    if steps.size == 0:
        raise ConversionError("Joint samples have too few rows after trimming.")
    max_step = float(np.max(steps))
    if max_step > max_step_rad:
        row, col = np.unravel_index(int(np.argmax(steps)), steps.shape)
        raise ConversionError(
            f"Joint dropout detected: {joint_names[col]} changed by {max_step:.3f} rad "
            f"between {times[row]:.6f}s and {times[row + 1]:.6f}s."
        )

    dt_s = np.diff(times)[:, None]
    speeds = steps / dt_s
    max_speed = float(np.max(speeds))
    if max_speed > max_speed_rad_s:
        row, col = np.unravel_index(int(np.argmax(speeds)), speeds.shape)
        raise ConversionError(
            f"Joint dropout detected: {joint_names[col]} implied {max_speed:.1f} rad/s "
            f"between {times[row]:.6f}s and {times[row + 1]:.6f}s."
        )


def make_timeline(start: float, end: float, rate_hz: float) -> np.ndarray:
    if rate_hz <= 0.0:
        raise ConversionError("Rate must be positive.")
    duration = end - start
    frame_count = int(math.floor(duration * rate_hz))
    if frame_count < 2:
        raise ConversionError(f"Selected clip is too short: {duration:.3f}s at {rate_hz:.1f} Hz.")
    return start + np.arange(frame_count, dtype=np.float64) / rate_hz


def interp_matrix(times: np.ndarray, values: np.ndarray, timeline: np.ndarray) -> np.ndarray:
    columns = [np.interp(timeline, times, values[:, idx]) for idx in range(values.shape[1])]
    return np.column_stack(columns).astype(np.float64)


def align_command_velocity(
    times: np.ndarray,
    values: np.ndarray,
    timeline: np.ndarray,
    rate_hz: float,
    requested_mode: str,
) -> tuple[np.ndarray, str]:
    mode = requested_mode
    if requested_mode == "auto":
        median_dt = float(np.median(np.diff(times))) if len(times) > 1 else math.inf
        mode = "linear" if median_dt <= (1.5 / rate_hz) else "hold"

    if mode == "linear":
        return interp_matrix(times, values, timeline), mode

    indices = np.searchsorted(times, timeline, side="right") - 1
    indices = np.clip(indices, 0, len(times) - 1)
    return values[indices].astype(np.float64), mode


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    if window % 2 == 0:
        window += 1
    pad = window // 2
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), axis=0, arr=padded)


def finite_difference(values: np.ndarray, dt_s: float) -> np.ndarray:
    edge_order = 2 if values.shape[0] >= 3 else 1
    return np.gradient(values, dt_s, axis=0, edge_order=edge_order)


def prepare_output_dir(path: Path, force: bool) -> None:
    if path.exists() and any(path.iterdir()) and not force:
        raise ConversionError(f"Output directory is not empty: {path}. Use --force to overwrite files.")
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, columns: list[str], data: np.ndarray) -> None:
    np.savetxt(path, data, delimiter=",", header=",".join(columns), comments="", fmt="%.10g")


def yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, np.integer, np.floating)):
        if isinstance(value, float):
            return f"{value:.10g}"
        return str(value)
    text = str(value)
    if text == "" or any(char in text for char in ":#[]{}*,&!|>'\"%@`"):
        return repr(text)
    return text


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    lines: list[str] = []

    def emit_mapping(mapping: dict[str, Any], indent: int) -> None:
        pad = " " * indent
        for key, value in mapping.items():
            if isinstance(value, dict):
                lines.append(f"{pad}{key}:")
                emit_mapping(value, indent + 2)
            elif isinstance(value, list):
                lines.append(f"{pad}{key}:")
                emit_list(value, indent + 2)
            else:
                lines.append(f"{pad}{key}: {yaml_scalar(value)}")

    def emit_list(items: list[Any], indent: int) -> None:
        pad = " " * indent
        for item in items:
            if isinstance(item, dict):
                lines.append(f"{pad}-")
                emit_mapping(item, indent + 2)
            elif isinstance(item, list):
                lines.append(f"{pad}-")
                emit_list(item, indent + 2)
            else:
                lines.append(f"{pad}- {yaml_scalar(item)}")

    emit_mapping(data, 0)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def import_message_type(get_message: Any, type_name: str, topic: str) -> Any:
    try:
        return get_message(type_name)
    except (AttributeError, ModuleNotFoundError, ImportError, ValueError) as exc:
        raise ConversionError(
            f"Could not import ROS message type {type_name!r} for topic {topic!r}. "
            "Source the Agibot/AIMDK workspace before converting raw HAL bags:\n"
            "  source <AIMDK_WORKSPACE>/install/setup.bash"
        ) from exc


def as_optional_arrays(
    name: str,
    times: list[float],
    values: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray] | None:
    if len(times) < 2:
        return None
    return as_arrays(name, times, values)


def extract_named_joint_fields(
    joints: Any,
    joint_names: list[str],
    fields: list[str],
) -> dict[str, np.ndarray] | None:
    name_to_joint = {joint.name: joint for joint in joints}
    if any(name not in name_to_joint for name in joint_names):
        return None
    return {
        field: np.asarray([float(getattr(name_to_joint[name], field)) for name in joint_names], dtype=np.float64)
        for field in fields
    }


def align_optional_series(
    times: np.ndarray,
    values: np.ndarray,
    timeline: np.ndarray,
    mode: str = "linear",
) -> np.ndarray:
    if mode == "hold":
        indices = np.searchsorted(times, timeline, side="right") - 1
        indices = np.clip(indices, 0, len(times) - 1)
        return values[indices].astype(np.float64)
    return interp_matrix(times, values, timeline)


def combine_group_values(
    groups: dict[str, NamedSeries],
    field: str,
    full_joint_names: list[str],
    timeline_len: int,
) -> np.ndarray | None:
    if any(group not in groups for group in HAL_JOINT_GROUPS):
        return None
    output = np.zeros((timeline_len, len(full_joint_names)), dtype=np.float64)
    for group, joint_names in HAL_JOINT_GROUPS.items():
        series = groups[group]
        if field not in series.values:
            return None
        values = series.values[field]
        for local_idx, joint_name in enumerate(joint_names):
            output[:, full_joint_names.index(joint_name)] = values[:, local_idx]
    return output


def selected_topics_for_raw_conversion(
    topic_types: dict[str, str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, str]]:
    selected: dict[str, str] = {}
    labels: dict[str, Any] = {}

    if args.joint_topic in topic_types:
        selected[args.joint_topic] = topic_types[args.joint_topic]
        labels[args.joint_topic] = ("joint_states", "joint_states")

    odom_topic = resolve_topic(args.odom_topic, DEFAULT_ODOM_TOPIC_CANDIDATES, topic_types, "footprint odom")
    selected[odom_topic] = topic_types[odom_topic]
    labels[odom_topic] = ("odom", "base_footprint")

    cmd_topic: str | None = None
    if args.cmd_topic is not None:
        cmd_topic = resolve_topic(args.cmd_topic, [], topic_types, "command velocity")
    else:
        for candidate in DEFAULT_CMD_TOPIC_CANDIDATES:
            if candidate in topic_types:
                cmd_topic = candidate
                break
    if cmd_topic is not None:
        selected[cmd_topic] = topic_types[cmd_topic]
        labels[cmd_topic] = ("cmd", "cmd_vel")

    for group, topic in HAL_STATE_TOPICS.items():
        if topic in topic_types:
            selected[topic] = topic_types[topic]
            labels[topic] = ("hal_state", group)
    for group, topic in HAL_COMMAND_TOPICS.items():
        if topic in topic_types:
            selected[topic] = topic_types[topic]
            labels[topic] = ("hal_command", group)

    return labels, selected


def read_raw_bag(args: argparse.Namespace, full_joint_names: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
    rosbag2_py, deserialize_message, get_message = import_rosbag_modules()

    storage_options = rosbag2_py.StorageOptions(uri=str(args.bag), storage_id=args.storage_id)
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    topic_labels, selected_topic_types = selected_topics_for_raw_conversion(topic_types, args)
    message_types = {
        topic: import_message_type(get_message, topic_type, topic)
        for topic, topic_type in selected_topic_types.items()
    }

    raw: dict[str, Any] = {
        "topic_types": topic_types,
        "joint_times": [],
        "joint_pos": [],
        "odom_times": [],
        "odom_values": [],
        "cmd_times": [],
        "cmd_values": [],
        "hal_state": {},
        "hal_command": {},
        "skipped": {
            "joint_states": 0,
            "hal_state": {},
            "hal_command": {},
        },
        "topics": {
            "joint_states": args.joint_topic if args.joint_topic in topic_types else None,
            "base_footprint": None,
            "cmd_vel": None,
            "hal_state": {},
            "hal_command": {},
        },
    }
    for group in HAL_JOINT_GROUPS:
        raw["hal_state"][group] = {"times": [], "position": [], "velocity": [], "effort": []}
        raw["hal_command"][group] = {
            "times": [],
            "position": [],
            "velocity": [],
            "effort": [],
            "stiffness": [],
            "damping": [],
        }
        raw["skipped"]["hal_state"][group] = 0
        raw["skipped"]["hal_command"][group] = 0

    while reader.has_next():
        topic, serialized_data, bag_time_ns = reader.read_next()
        if topic not in message_types:
            continue

        msg = deserialize_message(serialized_data, message_types[topic])
        msg_time = message_time_seconds(msg, bag_time_ns, args.time_source)
        kind, label = topic_labels[topic]

        if kind == "joint_states":
            name_to_index = {name: idx for idx, name in enumerate(msg.name)}
            if any(name not in name_to_index for name in full_joint_names):
                raw["skipped"]["joint_states"] += 1
                continue
            raw["joint_times"].append(msg_time)
            raw["joint_pos"].append(
                np.asarray([float(msg.position[name_to_index[name]]) for name in full_joint_names], dtype=np.float64)
            )
        elif kind == "odom":
            raw["topics"]["base_footprint"] = topic
            raw["odom_times"].append(msg_time)
            raw["odom_values"].append(parse_odom(msg))
        elif kind == "cmd":
            raw["topics"]["cmd_vel"] = topic
            raw["cmd_times"].append(msg_time)
            raw["cmd_values"].append(parse_command_velocity(msg))
        elif kind == "hal_state":
            group = label
            raw["topics"]["hal_state"][group] = topic
            fields = extract_named_joint_fields(msg.joints, HAL_JOINT_GROUPS[group], ["position", "velocity", "effort"])
            if fields is None:
                raw["skipped"]["hal_state"][group] += 1
                continue
            raw["hal_state"][group]["times"].append(msg_time)
            for field, value in fields.items():
                raw["hal_state"][group][field].append(value)
        elif kind == "hal_command":
            group = label
            raw["topics"]["hal_command"][group] = topic
            fields = extract_named_joint_fields(
                msg.joints,
                HAL_JOINT_GROUPS[group],
                ["position", "velocity", "effort", "stiffness", "damping"],
            )
            if fields is None:
                raw["skipped"]["hal_command"][group] += 1
                continue
            raw["hal_command"][group]["times"].append(msg_time)
            for field, value in fields.items():
                raw["hal_command"][group][field].append(value)

    return raw, topic_types


def build_named_series(
    name: str,
    topic: str,
    joint_names: list[str],
    data: dict[str, list[Any]],
    fields: list[str],
) -> NamedSeries | None:
    arrays = as_optional_arrays(name, data["times"], data[fields[0]])
    if arrays is None:
        return None
    times = arrays[0]
    values: dict[str, np.ndarray] = {fields[0]: arrays[1]}
    order = np.argsort(np.asarray(data["times"], dtype=np.float64))
    keep = np.ones(len(order), dtype=bool)
    sorted_times = np.asarray(data["times"], dtype=np.float64)[order]
    keep[1:] = np.diff(sorted_times) > 1e-9
    kept_order = order[keep]
    for field in fields[1:]:
        values[field] = np.vstack(data[field]).astype(np.float64)[kept_order]
    return NamedSeries(times=times, values=values, columns=joint_names, topic=topic)


def convert(args: argparse.Namespace) -> dict[str, Any]:
    full_joint_names = load_joint_order(args.full_joint_order_file)
    if len(full_joint_names) != 31:
        raise ConversionError(f"Expected 31 full-body joints, got {len(full_joint_names)}.")
    leg_indices = [full_joint_names.index(name) for name in LEG_JOINT_NAMES]

    raw, topic_types = read_raw_bag(args, full_joint_names)

    joint_arrays = as_optional_arrays("joint states", raw["joint_times"], raw["joint_pos"])
    odom_arrays = as_optional_arrays("footprint odom", raw["odom_times"], raw["odom_values"])
    cmd_arrays = as_optional_arrays("command velocity", raw["cmd_times"], raw["cmd_values"])
    if odom_arrays is None:
        raise ConversionError("Need /footprint_odom or /odom samples to build base_footprint.csv.")

    hal_state: dict[str, NamedSeries] = {}
    hal_command: dict[str, NamedSeries] = {}
    for group, joint_names in HAL_JOINT_GROUPS.items():
        topic = raw["topics"]["hal_state"].get(group)
        if topic:
            series = build_named_series(
                f"HAL {group} state",
                topic,
                joint_names,
                raw["hal_state"][group],
                ["position", "velocity", "effort"],
            )
            if series is not None:
                hal_state[group] = series
        topic = raw["topics"]["hal_command"].get(group)
        if topic:
            series = build_named_series(
                f"HAL {group} command",
                topic,
                joint_names,
                raw["hal_command"][group],
                ["position", "velocity", "effort", "stiffness", "damping"],
            )
            if series is not None:
                hal_command[group] = series

    timeline_sources: list[tuple[str, np.ndarray]] = [("base_footprint", odom_arrays[0])]
    if "leg" in hal_state:
        timeline_sources.append(("hal_leg_state", hal_state["leg"].times))
    if "leg" in hal_command:
        timeline_sources.append(("hal_leg_command", hal_command["leg"].times))
    if joint_arrays is not None:
        timeline_sources.append(("joint_states", joint_arrays[0]))
    for group, series in hal_state.items():
        if group != "leg":
            timeline_sources.append((f"hal_{group}_state", series.times))
    for group, series in hal_command.items():
        if group != "leg":
            timeline_sources.append((f"hal_{group}_command", series.times))
    if cmd_arrays is not None:
        timeline_sources.append(("cmd_vel", cmd_arrays[0]))

    if len(timeline_sources) < 2:
        raise ConversionError("Need at least base odom plus one joint source to convert the bag.")

    common_start = max(float(times[0]) for _, times in timeline_sources)
    common_end = min(float(times[-1]) for _, times in timeline_sources)
    clip_start = common_start + float(args.start)
    clip_end = common_start + float(args.end) if args.end is not None else common_end
    if clip_start >= clip_end:
        raise ConversionError(
            f"Invalid clip window: start={clip_start:.6f}s, end={clip_end:.6f}s. "
            "Check --start/--end and topic overlap."
        )
    if clip_start < common_start or clip_end > common_end:
        raise ConversionError(
            f"Requested clip [{clip_start:.6f}, {clip_end:.6f}] is outside common topic span "
            f"[{common_start:.6f}, {common_end:.6f}]."
        )

    timeline = make_timeline(clip_start, clip_end, args.rate)
    relative_time = timeline - timeline[0]
    dt_s = 1.0 / float(args.rate)

    prepare_output_dir(args.output, args.force)
    outputs: dict[str, str] = {}

    odom_times, odom_values = trim_with_neighbors(odom_arrays[0], odom_arrays[1], clip_start, clip_end)
    validate_gaps("footprint odom", odom_times, args.max_source_gap)
    odom_for_interp = odom_values.copy()
    odom_for_interp[:, 2] = np.unwrap(odom_for_interp[:, 2])
    base_footprint = interp_matrix(odom_times, odom_for_interp, timeline)
    base_footprint[:, 2] = np.arctan2(np.sin(base_footprint[:, 2]), np.cos(base_footprint[:, 2]))
    write_csv(args.output / "base_footprint.csv", ["x", "y", "yaw", "vx", "vy", "wz"], base_footprint)
    outputs["base_footprint"] = "base_footprint.csv"

    if cmd_arrays is not None:
        cmd_times, cmd_values = trim_with_neighbors(cmd_arrays[0], cmd_arrays[1], clip_start, clip_end)
        validate_gaps("command velocity", cmd_times, args.max_cmd_gap)
        cmd_vel, resolved_cmd_mode = align_command_velocity(cmd_times, cmd_values, timeline, args.rate, args.cmd_mode)
        write_csv(args.output / "cmd_vel.csv", ["vx", "vy", "wz"], cmd_vel)
        outputs["cmd_vel"] = "cmd_vel.csv"
    else:
        resolved_cmd_mode = "absent"

    if joint_arrays is not None:
        joint_times, joint_pos = trim_with_neighbors(joint_arrays[0], joint_arrays[1], clip_start, clip_end)
        validate_gaps("joint states", joint_times, args.max_source_gap)
        validate_joint_dropouts(
            joint_times,
            joint_pos,
            full_joint_names,
            args.max_joint_step_rad,
            args.max_joint_speed_rad_s,
        )
        joint_pos_fixed = interp_matrix(joint_times, joint_pos, timeline)
        joint_pos_smooth = moving_average(joint_pos_fixed, args.smooth_window)
        joint_vel_fixed = finite_difference(joint_pos_smooth, dt_s)
        leg_joint_pos = joint_pos_fixed[:, leg_indices]
        leg_joint_vel = joint_vel_fixed[:, leg_indices]
        write_csv(args.output / "joint_pos.csv", full_joint_names, joint_pos_fixed)
        write_csv(args.output / "joint_vel.csv", full_joint_names, joint_vel_fixed)
        write_csv(args.output / "leg_joint_pos.csv", LEG_JOINT_NAMES, leg_joint_pos)
        write_csv(args.output / "leg_joint_vel.csv", LEG_JOINT_NAMES, leg_joint_vel)
        outputs.update(
            {
                "joint_pos": "joint_pos.csv",
                "joint_vel": "joint_vel.csv",
                "leg_joint_pos": "leg_joint_pos.csv",
                "leg_joint_vel": "leg_joint_vel.csv",
            }
        )
    elif raw["skipped"]["joint_states"] and not args.allow_incomplete_joint_samples:
        raise ConversionError(
            f"Rejected bag because {raw['skipped']['joint_states']} /joint_states samples were missing at least one "
            "required X2 joint. Rerun with --allow-incomplete-joint-samples if this is expected."
        )

    aligned_hal_state: dict[str, NamedSeries] = {}
    aligned_hal_command: dict[str, NamedSeries] = {}
    for group, series in hal_state.items():
        times, values = trim_with_neighbors(series.times, series.values["position"], clip_start, clip_end)
        validate_gaps(f"HAL {group} state", times, args.max_source_gap)
        field_values: dict[str, np.ndarray] = {}
        for field, source_values in series.values.items():
            _, trimmed = trim_with_neighbors(series.times, source_values, clip_start, clip_end)
            field_values[field] = align_optional_series(times, trimmed, timeline)
        aligned = NamedSeries(times=timeline, values=field_values, columns=series.columns, topic=series.topic)
        aligned_hal_state[group] = aligned
        for field, data in field_values.items():
            output_name = f"hal_{group}_state_{field}.csv"
            write_csv(args.output / output_name, series.columns, data)
            outputs[f"hal_{group}_state_{field}"] = output_name

    for group, series in hal_command.items():
        times, values = trim_with_neighbors(series.times, series.values["position"], clip_start, clip_end)
        validate_gaps(f"HAL {group} command", times, args.max_source_gap)
        field_values = {}
        for field, source_values in series.values.items():
            _, trimmed = trim_with_neighbors(series.times, source_values, clip_start, clip_end)
            mode = "hold" if field in ("stiffness", "damping") else "linear"
            field_values[field] = align_optional_series(times, trimmed, timeline, mode=mode)
        aligned = NamedSeries(times=timeline, values=field_values, columns=series.columns, topic=series.topic)
        aligned_hal_command[group] = aligned
        for field, data in field_values.items():
            output_name = f"hal_{group}_command_{field}.csv"
            write_csv(args.output / output_name, series.columns, data)
            outputs[f"hal_{group}_command_{field}"] = output_name

    for field in ("position", "velocity", "effort"):
        combined = combine_group_values(aligned_hal_state, field, full_joint_names, len(timeline))
        if combined is not None:
            output_name = f"hal_full_state_{field}.csv"
            write_csv(args.output / output_name, full_joint_names, combined)
            outputs[f"hal_full_state_{field}"] = output_name

    for field in ("position", "velocity", "effort", "stiffness", "damping"):
        combined = combine_group_values(aligned_hal_command, field, full_joint_names, len(timeline))
        if combined is not None:
            output_name = f"hal_full_command_{field}.csv"
            write_csv(args.output / output_name, full_joint_names, combined)
            outputs[f"hal_full_command_{field}"] = output_name

    write_csv(args.output / "time.csv", ["time"], relative_time[:, None])
    outputs["time"] = "time.csv"

    metadata: dict[str, Any] = {
        "source_bag": str(args.bag),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "notes": args.notes,
        "rate_hz": float(args.rate),
        "duration_s": float(relative_time[-1] + dt_s),
        "num_frames": int(len(timeline)),
        "time_source": args.time_source,
        "common_topic_span_s": {
            "start": float(common_start),
            "end": float(common_end),
        },
        "clip_span_s": {
            "start": float(clip_start),
            "end": float(clip_end),
            "relative_start": float(args.start),
            "relative_end": float(args.end) if args.end is not None else float(common_end - common_start),
        },
        "topics": raw["topics"],
        "topic_types": topic_types,
        "timeline_sources": [name for name, _ in timeline_sources],
        "full_joint_order": full_joint_names,
        "leg_joint_order": LEG_JOINT_NAMES,
        "hal_joint_groups": HAL_JOINT_GROUPS,
        "outputs": outputs,
        "processing": {
            "output_rate_hz": float(args.rate),
            "joint_states_position": "linear_interpolation" if joint_arrays is not None else "absent",
            "joint_states_velocity": "finite_difference_from_smoothed_position" if joint_arrays is not None else "absent",
            "joint_smoothing_window_frames": int(args.smooth_window),
            "odom": "linear_interpolation_with_unwrapped_yaw",
            "cmd_vel": resolved_cmd_mode,
            "hal_state": "linear_interpolation",
            "hal_command_position_velocity_effort": "linear_interpolation",
            "hal_command_stiffness_damping": "zero_order_hold",
        },
        "validation": {
            "max_source_gap_s": float(args.max_source_gap),
            "max_cmd_gap_s": float(args.max_cmd_gap),
            "max_joint_step_rad": float(args.max_joint_step_rad),
            "max_joint_speed_rad_s": float(args.max_joint_speed_rad_s),
            "skipped_joint_samples_missing_required_names": int(raw["skipped"]["joint_states"]),
            "skipped_hal_state_samples_missing_required_names": raw["skipped"]["hal_state"],
            "skipped_hal_command_samples_missing_required_names": raw["skipped"]["hal_command"],
        },
    }
    write_yaml(args.output / "metadata.yaml", metadata)
    return metadata

def convert_legacy_joint_states(args: argparse.Namespace) -> dict[str, Any]:
    full_joint_names = load_joint_order(args.full_joint_order_file)
    if len(full_joint_names) != 31:
        raise ConversionError(f"Expected 31 full-body joints, got {len(full_joint_names)}.")
    leg_indices = [full_joint_names.index(name) for name in LEG_JOINT_NAMES]

    bag_data, topics = read_bag(args, full_joint_names)
    if bag_data.skipped_joint_samples and not args.allow_incomplete_joint_samples:
        raise ConversionError(
            f"Rejected bag because {bag_data.skipped_joint_samples} /joint_states samples were missing at least one "
            "required X2 joint. Re-record with the full joint aggregator, or rerun with "
            "--allow-incomplete-joint-samples if you are deliberately trimming around those samples."
        )

    common_start = max(bag_data.joint_times[0], bag_data.odom_times[0], bag_data.cmd_times[0])
    common_end = min(bag_data.joint_times[-1], bag_data.odom_times[-1], bag_data.cmd_times[-1])
    clip_start = common_start + float(args.start)
    clip_end = common_start + float(args.end) if args.end is not None else common_end
    if clip_start >= clip_end:
        raise ConversionError(
            f"Invalid clip window: start={clip_start:.6f}s, end={clip_end:.6f}s. "
            "Check --start/--end and topic overlap."
        )
    if clip_start < common_start or clip_end > common_end:
        raise ConversionError(
            f"Requested clip [{clip_start:.6f}, {clip_end:.6f}] is outside common topic span "
            f"[{common_start:.6f}, {common_end:.6f}]."
        )

    joint_times, joint_pos = trim_with_neighbors(bag_data.joint_times, bag_data.joint_pos, clip_start, clip_end)
    odom_times, odom_values = trim_with_neighbors(bag_data.odom_times, bag_data.odom_values, clip_start, clip_end)
    cmd_times, cmd_values = trim_with_neighbors(bag_data.cmd_times, bag_data.cmd_values, clip_start, clip_end)

    validate_gaps("joint states", joint_times, args.max_source_gap)
    validate_gaps("footprint odom", odom_times, args.max_source_gap)
    validate_gaps("command velocity", cmd_times, args.max_cmd_gap)
    validate_joint_dropouts(
        joint_times,
        joint_pos,
        full_joint_names,
        args.max_joint_step_rad,
        args.max_joint_speed_rad_s,
    )

    timeline = make_timeline(clip_start, clip_end, args.rate)
    relative_time = timeline - timeline[0]
    dt_s = 1.0 / float(args.rate)

    joint_pos_fixed = interp_matrix(joint_times, joint_pos, timeline)
    joint_pos_smooth = moving_average(joint_pos_fixed, args.smooth_window)
    joint_vel_fixed = finite_difference(joint_pos_smooth, dt_s)

    odom_for_interp = odom_values.copy()
    odom_for_interp[:, 2] = np.unwrap(odom_for_interp[:, 2])
    base_footprint = interp_matrix(odom_times, odom_for_interp, timeline)
    base_footprint[:, 2] = np.arctan2(np.sin(base_footprint[:, 2]), np.cos(base_footprint[:, 2]))

    cmd_vel, resolved_cmd_mode = align_command_velocity(
        cmd_times,
        cmd_values,
        timeline,
        args.rate,
        args.cmd_mode,
    )

    leg_joint_pos = joint_pos_fixed[:, leg_indices]
    leg_joint_vel = joint_vel_fixed[:, leg_indices]

    prepare_output_dir(args.output, args.force)
    write_csv(args.output / "joint_pos.csv", full_joint_names, joint_pos_fixed)
    write_csv(args.output / "joint_vel.csv", full_joint_names, joint_vel_fixed)
    write_csv(args.output / "leg_joint_pos.csv", LEG_JOINT_NAMES, leg_joint_pos)
    write_csv(args.output / "leg_joint_vel.csv", LEG_JOINT_NAMES, leg_joint_vel)
    write_csv(args.output / "base_footprint.csv", ["x", "y", "yaw", "vx", "vy", "wz"], base_footprint)
    write_csv(args.output / "cmd_vel.csv", ["vx", "vy", "wz"], cmd_vel)
    write_csv(args.output / "time.csv", ["time"], relative_time[:, None])

    metadata: dict[str, Any] = {
        "source_bag": str(args.bag),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "notes": args.notes,
        "rate_hz": float(args.rate),
        "duration_s": float(relative_time[-1] + dt_s),
        "num_frames": int(len(timeline)),
        "time_source": args.time_source,
        "common_topic_span_s": {
            "start": float(common_start),
            "end": float(common_end),
        },
        "clip_span_s": {
            "start": float(clip_start),
            "end": float(clip_end),
            "relative_start": float(args.start),
            "relative_end": float(args.end) if args.end is not None else float(common_end - common_start),
        },
        "topics": {
            "joint_states": topics.joint,
            "base_footprint": topics.odom,
            "cmd_vel": topics.cmd,
        },
        "topic_types": {
            "joint_states": bag_data.topic_types[topics.joint],
            "base_footprint": bag_data.topic_types[topics.odom],
            "cmd_vel": bag_data.topic_types[topics.cmd],
        },
        "full_joint_order": full_joint_names,
        "leg_joint_order": LEG_JOINT_NAMES,
        "outputs": {
            "joint_pos": "joint_pos.csv",
            "joint_vel": "joint_vel.csv",
            "leg_joint_pos": "leg_joint_pos.csv",
            "leg_joint_vel": "leg_joint_vel.csv",
            "base_footprint": "base_footprint.csv",
            "cmd_vel": "cmd_vel.csv",
            "time": "time.csv",
        },
        "processing": {
            "joint_position": "linear_interpolation",
            "joint_velocity": "finite_difference_from_smoothed_position",
            "joint_smoothing_window_frames": int(args.smooth_window),
            "odom": "linear_interpolation_with_unwrapped_yaw",
            "cmd_vel": resolved_cmd_mode,
        },
        "validation": {
            "max_source_gap_s": float(args.max_source_gap),
            "max_cmd_gap_s": float(args.max_cmd_gap),
            "max_joint_step_rad": float(args.max_joint_step_rad),
            "max_joint_speed_rad_s": float(args.max_joint_speed_rad_s),
            "skipped_joint_samples_missing_required_names": int(bag_data.skipped_joint_samples),
        },
    }
    write_yaml(args.output / "metadata.yaml", metadata)
    return metadata


def main() -> int:
    args = parse_args()
    try:
        metadata = convert(args)
    except ConversionError as exc:
        print(f"conversion failed: {exc}", file=sys.stderr)
        return 2

    print(f"wrote {metadata['num_frames']} frames at {metadata['rate_hz']} Hz to {args.output}")
    print(f"duration: {metadata['duration_s']:.3f}s")
    print(f"joint topic: {metadata['topics'].get('joint_states')}")
    print(f"odom topic: {metadata['topics'].get('base_footprint')}")
    print(f"cmd topic: {metadata['topics'].get('cmd_vel')} ({metadata['processing']['cmd_vel']})")
    hal_state = metadata["topics"].get("hal_state", {})
    hal_command = metadata["topics"].get("hal_command", {})
    if any(hal_state.values()) or any(hal_command.values()):
        print(f"HAL state topics: {hal_state}")
        print(f"HAL command topics: {hal_command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
