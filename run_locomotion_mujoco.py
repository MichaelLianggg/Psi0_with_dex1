#!/usr/bin/env python3
"""Run the PSI0 locomotion policy in the Unitree G1 MuJoCo model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

if not hasattr(mujoco, "MjModel"):
    raise ImportError(
        "The official MuJoCo Python package is not installed. "
        "Install it with: python -m pip install mujoco"
    )

from psi0_locomotion_bundle.deploy.config import Config
from psi0_locomotion_bundle.deploy.helpers.policy_unified import LocoManipLowLevelPolicy


ROOT = Path(__file__).resolve().parent
DEFAULT_SCENE = ROOT / "mujoco" / "scene_29dof.xml"
DEFAULT_CONFIG = (
    ROOT
    / "psi0_locomotion_bundle"
    / "deploy"
    / "configs"
    / "g1_loco_manip_gait.yaml"
)

JOINT_NAMES = (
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
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--vx", type=float, default=0.0, help="Forward velocity in m/s.")
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral velocity in m/s.")
    parser.add_argument("--dyaw", type=float, default=0.0, help="Yaw rate in rad/s.")
    parser.add_argument(
        "--warmup", type=float, default=2.0, help="Standing time before applying velocity commands."
    )
    parser.add_argument(
        "--duration", type=float, default=0.0, help="Run time in seconds; 0 runs until the viewer closes."
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-realtime", action="store_true", help="Run physics as fast as possible.")
    parser.add_argument("--log-interval", type=float, default=1.0)
    return parser.parse_args()


def gravity_orientation(quaternion_wxyz: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quaternion_wxyz
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def get_model_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qpos_indices = []
    qvel_indices = []
    actuator_indices = []
    for name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"Joint {name!r} is missing from the MuJoCo model.")
        qpos_indices.append(model.jnt_qposadr[joint_id])
        qvel_indices.append(model.jnt_dofadr[joint_id])

        matches = np.flatnonzero(model.actuator_trnid[:, 0] == joint_id)
        if matches.size != 1:
            raise ValueError(f"Expected one actuator for {name!r}, found {matches.size}.")
        actuator_indices.append(matches[0])

    return (
        np.asarray(qpos_indices, dtype=np.int32),
        np.asarray(qvel_indices, dtype=np.int32),
        np.asarray(actuator_indices, dtype=np.int32),
    )


def sensor_slice(model: mujoco.MjModel, name: str) -> slice:
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sensor_id < 0:
        raise ValueError(f"Sensor {name!r} is missing from the MuJoCo model.")
    start = model.sensor_adr[sensor_id]
    return slice(start, start + model.sensor_dim[sensor_id])


def clipped_command(args: argparse.Namespace, cfg: Config, walking: bool) -> np.ndarray:
    ranges = cfg.command_ranges
    return np.array(
        [
            np.clip(args.vx, *ranges["vx"]) if walking else 0.0,
            np.clip(args.vy, *ranges["vy"]) if walking else 0.0,
            np.clip(args.dyaw, *ranges["dyaw"]) if walking else 0.0,
            float(walking),
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )


def main() -> None:
    args = parse_args()
    if args.headless and args.duration <= 0.0:
        raise ValueError("--headless requires a positive --duration.")

    cfg = Config(args.config)
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    model.opt.timestep = float(cfg.simulation_dt)

    if len(JOINT_NAMES) != cfg.num_dof or model.nu < cfg.num_dof:
        raise ValueError(
            f"Expected a {cfg.num_dof}-DoF policy/model, got {len(JOINT_NAMES)} joints and {model.nu} actuators."
        )

    qpos_idx, qvel_idx, actuator_idx = get_model_indices(model)
    imu_quat_slice = sensor_slice(model, "imu_quat")
    imu_gyro_slice = sensor_slice(model, "imu_gyro")
    policy = LocoManipLowLevelPolicy(cfg)

    data.qpos[qpos_idx] = cfg.default_angles
    mujoco.mj_forward(model, data)

    target_q = cfg.default_angles.copy()
    kp = cfg.kps.copy()
    kd = cfg.kds.copy()
    ctrl_low = model.actuator_ctrlrange[actuator_idx, 0]
    ctrl_high = model.actuator_ctrlrange[actuator_idx, 1]
    decimation = int(cfg.control_decimation)
    if decimation < 1:
        raise ValueError("control_decimation must be at least 1.")

    viewer = None
    if not args.headless:
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(model, data)

    wall_start = time.perf_counter()
    next_step_time = wall_start
    last_log_time = -np.inf
    step = 0
    max_tau = 0.0

    print(
        f"Loaded {args.scene}\n"
        f"physics={1.0 / model.opt.timestep:.0f} Hz, policy={1.0 / cfg.control_dt:.0f} Hz, "
        f"command=[{args.vx:.3f}, {args.vy:.3f}, {args.dyaw:.3f}]"
    )

    try:
        while (viewer is None or viewer.is_running()) and (
            args.duration <= 0.0 or data.time < args.duration
        ):
            if step % decimation == 0:
                qj = data.qpos[qpos_idx].astype(np.float32).copy()
                dqj = data.qvel[qvel_idx].astype(np.float32).copy()
                quaternion = data.sensordata[imu_quat_slice].astype(np.float32).copy()
                omega = data.sensordata[imu_gyro_slice].astype(np.float32).copy()
                walking = data.time >= args.warmup and any(
                    abs(value) > 1e-6 for value in (args.vx, args.vy, args.dyaw)
                )
                command = clipped_command(args, cfg, walking)

                _, action, policy_target = policy.inference(
                    command,
                    gravity_orientation(quaternion),
                    omega,
                    qj,
                    dqj,
                )
                if not np.all(np.isfinite(action)):
                    raise FloatingPointError("Policy produced a non-finite action.")
                target_q[cfg.action_idx] = policy_target

            qj = data.qpos[qpos_idx]
            dqj = data.qvel[qvel_idx]
            torque = kp * (target_q - qj) - kd * dqj
            torque = np.clip(torque, ctrl_low, ctrl_high)
            data.ctrl[actuator_idx] = torque
            max_tau = max(max_tau, float(np.max(np.abs(torque))))

            mujoco.mj_step(model, data)
            step += 1

            if data.time - last_log_time >= args.log_interval:
                print(
                    f"t={data.time:6.2f}s height={data.qpos[2]:.3f}m "
                    f"max_joint_error={np.max(np.abs(target_q - qj)):.3f}rad "
                    f"max_tau={max_tau:.1f}Nm"
                )
                last_log_time = data.time
                max_tau = 0.0

            if data.qpos[2] < 0.35 or not np.all(np.isfinite(data.qpos)):
                raise RuntimeError(f"Fall/non-finite state detected at t={data.time:.2f}s.")

            if viewer is not None:
                viewer.sync()

            if not args.no_realtime:
                next_step_time += model.opt.timestep
                sleep_time = next_step_time - time.perf_counter()
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
