import threading
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from robot_control.remote_controller import RemoteController


ROOT = Path(__file__).resolve().parents[3]
SCENE = ROOT / "mujoco" / "scene_29dof.xml"


class MujocoBodyController:
    """MuJoCo implementation of the body API consumed by RobotTaskmaster."""

    def __init__(self, config, headless=False):
        self.config = config
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(config.simulation_dt)
        self.remote_controller = RemoteController()
        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.qpos_idx = np.array([self.model.jnt_qposadr[i] for i in range(1, 30)])
        self.qvel_idx = np.array([self.model.jnt_dofadr[i] for i in range(1, 30)])
        self.actuator_idx = np.arange(29)
        self.target_q = config.default_angles.copy()
        self.target_tau = np.zeros(29, dtype=np.float32)
        self.data.qpos[self.qpos_idx] = config.default_angles
        mujoco.mj_forward(self.model, self.data)

        self.viewer = None
        if not headless:
            from mujoco import viewer as mujoco_viewer

            self.viewer = mujoco_viewer.launch_passive(self.model, self.data)

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        next_step = time.perf_counter()
        ctrl_low = self.model.actuator_ctrlrange[self.actuator_idx, 0]
        ctrl_high = self.model.actuator_ctrlrange[self.actuator_idx, 1]
        while not self.stop_event.is_set() and (self.viewer is None or self.viewer.is_running()):
            with self.lock:
                q = self.data.qpos[self.qpos_idx]
                dq = self.data.qvel[self.qvel_idx]
                torque = self.config.kps * (self.target_q - q) - self.config.kds * dq
                torque += self.target_tau
                self.data.ctrl[self.actuator_idx] = np.clip(torque, ctrl_low, ctrl_high)
                mujoco.mj_step(self.model, self.data)
                if self.viewer is not None:
                    self.viewer.sync()
            next_step += self.model.opt.timestep
            delay = next_step - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)

    def ctrl_whole_body(self, q_target, tauff_target, lower_q_target, lower_tauff_target, is_first=False):
        with self.lock:
            self.target_q = np.concatenate((lower_q_target, q_target)).astype(np.float32)
            self.target_tau = np.concatenate((lower_tauff_target, tauff_target)).astype(np.float32)

    def get_current_motor_q(self):
        with self.lock:
            return self.data.qpos[self.qpos_idx].copy()

    def get_current_motor_dq(self):
        with self.lock:
            return self.data.qvel[self.qvel_idx].copy()

    def get_current_motor_tau_est(self):
        with self.lock:
            return self.data.actuator_force[self.actuator_idx].copy()

    def get_current_dual_arm_q(self):
        return self.get_current_motor_q()[15:]

    def get_current_dual_arm_dq(self):
        return self.get_current_motor_dq()[15:]

    def get_imu_data(self):
        with self.lock:
            quat = self.data.sensor("imu_quat").data.copy()
            gyro = self.data.sensor("imu_gyro").data.copy()
            accel = self.data.sensor("imu_acc").data.copy()
        w, x, y, z = quat
        rpy = np.array([
            np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0)),
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ])
        return SimpleNamespace(quaternion=quat, gyroscope=gyro, accelerometer=accel, rpy=rpy)

    def get_odom_data(self):
        with self.lock:
            position = self.data.qpos[:3].copy()
            quaternion = self.data.qpos[3:7].copy()
            velocity = self.data.qvel[:3].copy()
        return {
            "position": position,
            "velocity": velocity,
            "orientation_rpy": self.get_imu_data().rpy,
            "orientation_quaternion": quaternion,
        }

    def shutdown(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)
        if self.viewer is not None:
            self.viewer.close()

    def reset(self):
        with self.lock:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.qpos_idx] = self.config.default_angles
            self.target_q = self.config.default_angles.copy()
            self.target_tau[:] = 0.0
            mujoco.mj_forward(self.model, self.data)


class MujocoHandController:
    def __init__(self):
        self.q = np.zeros(14, dtype=np.float64)

    def get_current_dual_hand_q(self):
        return self.q.copy()

    def get_current_dual_hand_pressure(self):
        return np.zeros((18, 12), dtype=np.float64)

    def ctrl_open_close(self, left_is_closed, right_is_closed):
        self.q[:7] = float(left_is_closed)
        self.q[7:] = float(right_is_closed)

    def ctrl_dual_hand(self, right, left):
        self.q[:] = np.concatenate((left, right))

    def shutdown(self):
        pass

    def reset(self):
        self.q[:] = 0.0
