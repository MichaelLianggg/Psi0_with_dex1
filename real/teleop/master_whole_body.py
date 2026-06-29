import os
import sys
import threading
import time
import traceback
from collections import deque
from multiprocessing import (Array, Event, Lock, Manager, Process, Queue,
                             shared_memory)
import csv
import mujoco
import numpy as np
import torch
from merger import DataMerger
from robot_control.robot_body_ik import G1_29_BodyIK
from utils.logger import logger
from writers import IKDataWriter
from robot_control.compute_tau import GetTauer

from scipy.spatial.transform import Rotation


current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from constants import *

CONTROL_DELAY = 0.02


def quatToEuler(quat):
    eulerVec = np.zeros(3)
    qw = quat[0] 
    qx = quat[1] 
    qy = quat[2]
    qz = quat[3]
    # roll (x-axis rotation)
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    eulerVec[0] = np.arctan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2 * (qw * qy - qz * qx)
    if np.abs(sinp) >= 1:
        eulerVec[1] = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
    else:
        eulerVec[1] = np.arcsin(sinp)

    # yaw (z-axis rotation)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    eulerVec[2] = np.arctan2(siny_cosp, cosy_cosp)
    
    return eulerVec


class RobotTaskmaster:
    def __init__(
        self, task_name, shared_data, robot_shm_array, teleop_shm_array, robot="h1"
    ): 
        
        self.get_tauer = GetTauer()

        self.task_name = task_name
        self.robot = robot
        self.hand_type = shared_data.get("hand_type", "dex3")
        self.dex1_control_mode = shared_data.get("dex1_control_mode", "gesture_open_close")
        self.dex1_open_q = float(shared_data.get("dex1_open_q", 0.0))
        self.dex1_close_q = float(shared_data.get("dex1_close_q", 5.5))
        self.dex1_fist_threshold = float(shared_data.get("dex1_fist_threshold", 0.85))
        self.dex1_open_threshold = float(shared_data.get("dex1_open_threshold", 0.55))
        self.dex1_fist_polarity = shared_data.get("dex1_fist_polarity", "high_is_fist")
        self.dex1_debug = bool(shared_data.get("dex1_debug", False))
        self.avp_locomotion_enabled = bool(shared_data.get("avp_locomotion", False))
        self.simulation = bool(shared_data.get("simulation", False))
        self.reset_avp_calibration_on_start = bool(
            shared_data.get("reset_avp_calibration_on_start", False)
        )
        self.dex1_debug_interval_sec = 0.75
        self._last_dex1_debug_ts = 0.0
        self._left_hand_closed = False
        self._right_hand_closed = False

        self.shared_data = shared_data
        self.episode_kill_event = shared_data["kill_event"]
        self.session_start_event = shared_data["session_start_event"]
        self.failure_event = shared_data["failure_event"]  # TODO: redundent
        self.end_event = shared_data["end_event"]  # TODO: redundent

        self.robot_shm_array = robot_shm_array
        self.teleop_shm_array = teleop_shm_array

        self.teleop_lock = Lock()

        # Controller parameters
        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0

        # AMO parameters
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.scales_ang_vel = 0.25
        self.scales_dof_vel = 0.05

        self.nj = 29
        self.n_priv = 3
        self.n_proprio = 3 + 2 + 2 + 23 * 3 + 2 + 15 # no wrist joint (model input)
        self.history_len = 10
        self.extra_history_len = 25
        self._n_demo_dof = 8 # 4+4 no wrist joint

        self.default_dof_pos = np.array([
                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                0.0, 0.0, 0.0,
                0.5, 0.0, 0.2, 0.3, 0.0, 0.0, 0.0,
                0.5, 0.0, -0.2, 0.3, 0.0, 0.0, 0.0,
            ])
        
        self.motorstate = np.zeros(self.nj, dtype=np.float32)
        self.velstate = np.zeros(self.nj, dtype=np.float32)
        self.quat = np.zeros(4, dtype=np.float32)
        self.ang_vel = np.zeros(3, dtype=np.float32)
        self.last_action = np.zeros(self.nj)
        self.action_scale = 0.25
        
        self.demo_obs_template = np.zeros((8 + 3 + 3 + 3, ))
        self.demo_obs_template[:self._n_demo_dof] = self.default_dof_pos[np.r_[15:19, 22:26]]
        self.demo_obs_template[self._n_demo_dof+6:self._n_demo_dof+9] = 0.75
        
        self.target_yaw = 0.0 
        self.reset_yaw_offset = True
        self.yaw_offset = 0.0
        self.dyaw = 0.0

        self.dt = 0.02

        self._in_place_stand_flag = True
        self.gait_cycle = np.array([0.25, 0.25])
        self.gait_freq = 1.3
        self.control_dt = 0.02

        # self.gait_cycle = np.remainder(self.gait_cycle + self.control_dt * self.gait_freq, 1.0)
        # if self._in_place_stand_flag and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) or (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
        #     self.gait_cycle = np.array([0.25, 0.25])
        # if (not self._in_place_stand_flag) and ((np.abs(self.gait_cycle[0] - 0.25) < 0.05) and (np.abs(self.gait_cycle[1] - 0.25) < 0.05)):
        #     self.gait_cycle = np.array([0.25, 0.75])

        self.proprio_history_buf = deque(maxlen=self.history_len)
        self.extra_history_buf = deque(maxlen=self.extra_history_len)
        for i in range(self.history_len):
            self.proprio_history_buf.append(np.zeros(self.n_proprio))
        for i in range(self.extra_history_len):
            self.extra_history_buf.append(np.zeros(self.n_proprio))
        
        self.adapter = torch.jit.load("adapter_jit.pt", map_location=self.device)
        self.adapter.eval()
        for param in self.adapter.parameters():
            param.requires_grad = False
        
        norm_stats = torch.load("adapter_norm_stats.pt", weights_only=False)
        self.input_mean = torch.tensor(norm_stats['input_mean'], device=self.device, dtype=torch.float32)
        self.input_std = torch.tensor(norm_stats['input_std'], device=self.device, dtype=torch.float32)
        self.output_mean = torch.tensor(norm_stats['output_mean'], device=self.device, dtype=torch.float32)
        self.output_std = torch.tensor(norm_stats['output_std'], device=self.device, dtype=torch.float32)

        # self.adapter_input = torch.zeros((1, 8 + 4), device=self.device, dtype=torch.float32)
        self.adapter_output = torch.zeros((1, 15), device=self.device, dtype=torch.float32)

        # initialize parameters for torso
        self.torso_height = 0.75
        self.torso_roll = 0.0
        self.torso_pitch = 0.0
        self.torso_yaw = 0.0

        self.prev_torso_roll   = 0.0
        self.prev_torso_pitch  = 0.0
        self.prev_torso_yaw    = 0.0
        self.prev_torso_height = 0.75
        self.prev_arm = None
        self.prev_hand = None

        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_vyaw = 0.0
        self.prev_dyaw = 0.0
        self.prev_target_yaw = 0.0
        self.avp_origin_pos = None
        self.avp_origin_yaw = None
        self.prev_avp_pos = None
        self.prev_avp_time = None
        self.filtered_vx = 0.0
        self.filtered_vy = 0.0
        self.filtered_vyaw = 0.0
        self._avp_prev_yaw_err = 0.0
        self._avp_last_valid_time = 0.0

        # self.tau_history = []
        # self.tau_log_path = f"tau_log_{int(time.time())}.csv"
        # self.tau_file = open(self.tau_log_path, mode='w', newline='')
        # self.tau_writer = csv.writer(self.tau_file)
        
        # self.tau_writer.writerow(['t', 'tau_22', 'tau_23', 'tau_24', 'tau_25', 'tau_26', 'tau_27', 'tau_28'])

        # self.start_time = time.time()
        
        try:
            if robot == "g1":
                logger.info("Using g1 controllers")
                self.body_ik = G1_29_BodyIK(Visualization=False)
                print("body_ik ok!")
                if self.simulation:
                    from robot_control.mujoco_sim import MujocoBodyController, MujocoHandController

                    self.body_ctrl = MujocoBodyController(
                        self.body_ik.locomotion_config,
                        headless=bool(shared_data.get("sim_headless", False)),
                    )
                else:
                    from robot_control.robot_body import G1_29_BodyController

                    self.body_ctrl = G1_29_BodyController()
                print("body_ctrl ok!")
                self.dual_hand_data_lock = Lock()
                dual_hand_state_array = Array(
                    "d", 14, lock=False
                )  # [output] current left, right hand state(14) data.
                dual_hand_action_array = Array(
                    "d", 14, lock=False
                )  # [output] current left, right hand action(14) data.
                self.hand_shm = shared_memory.SharedMemory(
                    create=True, size=14 * np.dtype(np.float64).itemsize
                )
                self.hand_shm_array = np.ndarray(
                    (14,), dtype=np.float64, buffer=self.hand_shm.buf
                )

                if self.simulation:
                    self.hand_ctrl = MujocoHandController()
                elif self.hand_type == "dex1":
                    from robot_control.robot_hand_unitree import Dex1_1_Controller

                    self.hand_ctrl = Dex1_1_Controller(
                        open_q=self.dex1_open_q,
                        close_q=self.dex1_close_q,
                    )
                else:
                    from robot_control.robot_hand_unitree import Dex3_1_Controller

                    self.hand_ctrl = Dex3_1_Controller(
                        self.hand_shm_array,
                        self.dual_hand_data_lock,
                        dual_hand_state_array,
                        dual_hand_action_array,
                    )
            else:
                logger.error("unknown robot")
                exit(-1)
        except Exception as e:
            logger.error(f"Master: failed initalizing controllers/ik_solvers: {e}")
            traceback.print_exc()
            logger.error(f"Master: exiting")
            exit(-1)

        self.first = True
        self.merge_proc = None
        self.ik_writer = None
        self.running = False
        # self.h1_lock = Lock()
        self._idx = 0

    def extract_yaw_from_head_mat(self, head_mat):
        if head_mat is None or head_mat.shape[0] < 3 or head_mat.shape[1] < 3:
            return None
        return float(np.arctan2(head_mat[1, 0], head_mat[0, 0]))

    def reset_avp_locomotion_calibration(self, head_mat):
        self.avp_origin_pos = np.array(head_mat[:3, 3], dtype=np.float64)
        self.avp_origin_yaw = self.extract_yaw_from_head_mat(head_mat)
        self.prev_avp_pos = self.avp_origin_pos.copy()
        self.prev_avp_time = time.time()
        self.filtered_vx = 0.0
        self.filtered_vy = 0.0
        self.filtered_vyaw = 0.0
        self._avp_prev_yaw_err = 0.0

    def update_avp_locomotion_command(self, head_mat):
        now = time.time()
        max_vx, max_vy, max_vyaw = 0.35, 0.25, 0.5
        deadband_xy, deadband_yaw = 0.05, 0.1
        jump_thresh = 0.35
        alpha = 0.1

        if head_mat is None or not np.all(np.isfinite(head_mat)) or np.allclose(head_mat, 0.0):
            self.vx = self.vy = self.vyaw = 0.0
            return

        curr_pos = np.array(head_mat[:3, 3], dtype=np.float64)
        curr_yaw = self.extract_yaw_from_head_mat(head_mat)
        if curr_yaw is None:
            self.vx = self.vy = self.vyaw = 0.0
            return

        if self.avp_origin_pos is None or self.avp_origin_yaw is None:
            self.reset_avp_locomotion_calibration(head_mat)
            self.vx = self.vy = self.vyaw = 0.0
            return

        dt = max(now - self.prev_avp_time, 1e-3) if self.prev_avp_time is not None else self.dt
        step_delta = curr_pos - self.prev_avp_pos if self.prev_avp_pos is not None else np.zeros(3)
        if np.linalg.norm(step_delta) > jump_thresh:
            self.vx = self.vy = self.vyaw = 0.0
            self.prev_avp_time = now
            return

        rel_pos_world = curr_pos - self.avp_origin_pos
        c0 = np.cos(self.avp_origin_yaw)
        s0 = np.sin(self.avp_origin_yaw)
        rel_x = c0 * rel_pos_world[0] + s0 * rel_pos_world[1]
        rel_y = -s0 * rel_pos_world[0] + c0 * rel_pos_world[1]

        raw_vx = rel_x * 2.0
        raw_vy = rel_y * 2.0
        if abs(raw_vx) < deadband_xy:
            raw_vx = 0.0
        if abs(raw_vy) < deadband_xy:
            raw_vy = 0.0

        yaw_err = curr_yaw - self.avp_origin_yaw
        yaw_err = (yaw_err + np.pi) % (2 * np.pi) - np.pi
        raw_vyaw = (yaw_err - self._avp_prev_yaw_err) / dt
        if abs(raw_vyaw) < deadband_yaw:
            raw_vyaw = 0.0

        self.filtered_vx = (1 - alpha) * self.filtered_vx + alpha * raw_vx
        self.filtered_vy = (1 - alpha) * self.filtered_vy + alpha * raw_vy
        self.filtered_vyaw = (1 - alpha) * self.filtered_vyaw + alpha * raw_vyaw

        self.vx = float(np.clip(self.filtered_vx, -max_vx, max_vx))
        self.vy = float(np.clip(self.filtered_vy, -max_vy, max_vy))
        self.vyaw = float(np.clip(self.filtered_vyaw, -max_vyaw, max_vyaw))
        # At the end of update_avp_locomotion_command, after clipping:
        if abs(self.filtered_vx) < 0.08: self.vx = 0.0
        if abs(self.filtered_vy) < 0.08: self.vy = 0.0  
        if abs(self.filtered_vyaw) < 0.08: self.vyaw = 0.0
        self._avp_prev_yaw_err = yaw_err
        self.prev_avp_pos = curr_pos
        self.prev_avp_time = now

        if self.shared_data.get("debug", False):
            logger.debug(
                "AVP locomotion | yaw=%.3f rel_pos=[%.3f, %.3f, %.3f] cmd=[vx=%.3f, vy=%.3f, vyaw=%.3f]",
                curr_yaw,
                rel_pos_world[0],
                rel_pos_world[1],
                rel_pos_world[2],
                self.vx,
                self.vy,
                self.vyaw,
            )
    
    

    def safelySetMotor(self, sol_q, last_sol_q, tau_ff):
        arm_q_poseList = sol_q[15:]
        arm_q_tau_ff = tau_ff[15:]
        lower_q_poseList = sol_q[:15]
        lower_q_tau_ff = tau_ff[:15]
        dynamic_thresholds = np.array(
            [np.pi / 2] * 15 # lower body
            + [np.pi / 3] * 5  # left shoulder and elbow
            + [np.pi] * 2  # left wrists
            + [np.pi / 3] * 5
            + [np.pi] * 2
        )
        if last_sol_q is None:
            self.body_ctrl.ctrl_whole_body(arm_q_poseList, arm_q_tau_ff, lower_q_poseList, lower_q_tau_ff, True)
            return True

        if last_sol_q is not None and np.any(
            np.abs(last_sol_q - sol_q) > dynamic_thresholds
        ):
            logger.error("Master: ik movement too large!")
            return False

        logger.debug("Master: preparing to set motor")
        self.body_ctrl.ctrl_whole_body(arm_q_poseList, arm_q_tau_ff, lower_q_poseList, lower_q_tau_ff)
        logger.debug("Master: motor set")
        return True

    def setHandMotors(self, right_qpos, left_qpos):
        if right_qpos is not None and left_qpos is not None:
            right_hand_angles = [1.7 - right_qpos[i] for i in [4, 6, 2, 0]]
            right_hand_angles.append(1.2 - right_qpos[8])
            right_hand_angles.append(0.5 - right_qpos[9])

            left_hand_angles = [1.7 - left_qpos[i] for i in [4, 6, 2, 0]]
            left_hand_angles.append(1.2 - left_qpos[8])
            left_hand_angles.append(0.5 - left_qpos[9])
            self.hand_ctrl.ctrl_dual_hand(right_hand_angles, left_hand_angles)
            # self.left_hand_array[:] = left_qpos
            # self.right_hand_array[:] = right_qpos
            # self.hand_ctrl.ctrl_dual_hand(right_qpos, left_qpos)
        return left_qpos, right_qpos

    def _is_hand_closed_from_qpos(self, qpos, was_closed, is_left=False):
        if qpos is None or len(qpos) == 0:
            return was_closed

        signal = float(np.mean(np.array(qpos)[[0, 2, 4, 6]]))

        # invert LEFT hand only
        if is_left:
            signal = -signal

        #Polarity logic
        if self.dex1_fist_polarity == "low_is_fist":
            if signal <= self.dex1_fist_threshold:
                return True
            if signal >= self.dex1_open_threshold:
                return False
            return was_closed

        # normal case
        if signal >= self.dex1_fist_threshold:
            return True
        if signal <= self.dex1_open_threshold:
            return False

        return was_closed

    def _fist_signal_from_qpos(self, qpos):
        if qpos is None or len(qpos) == 0:
            return float("nan")
        return float(np.mean(np.array(qpos)[[0, 2, 4, 6]]))

    def _maybe_print_dex1_debug(self, left_signal, right_signal, left_cmd_q, right_cmd_q):
        if not self.dex1_debug:
            return
        now = time.time()
        if now - self._last_dex1_debug_ts < self.dex1_debug_interval_sec:
            return
        self._last_dex1_debug_ts = now

        polarity_label = (
            "normal(high_is_fist)"
            if self.dex1_fist_polarity == "high_is_fist"
            else "inverted(low_is_fist)"
        )
        left_state = "closed" if self._left_hand_closed else "open"
        right_state = "closed" if self._right_hand_closed else "open"
        print(
            "[Dex1 Debug] "
            f"polarity={polarity_label}, "
            f"left_signal={left_signal:.3f}, right_signal={right_signal:.3f}, "
            f"left_state={left_state}, right_state={right_state}, "
            f"left_cmd_q={left_cmd_q:.3f}, right_cmd_q={right_cmd_q:.3f}"
        )

    def start(self):
        # logger.debug(f"Master: Process ID (PID) {os.getpid()}")
        try:
            stabilize_thread = threading.Thread(target=self.maintain_standing, daemon=True)
            self.reset_yaw_offset = True 
            stabilize_thread.start()
            while not self.end_event.is_set():
                logger.info("Master: waiting to start")
                self.session_start_event.wait() # print s to teleop
                logger.info(
                    "Master: start event recvd. clearing start event. starting session"
                )
                self.reset_yaw_offset = True
                self.run_session()
                logger.debug("Master: merging data...")
                if not self.failure_event.is_set():
                    self.merge_data()  # TODO: maybe a separate thread?
                    logger.info("Master: merge finished. Preparing for a new run...")
                else:
                    # self.delete_last_data()
                    logger.info(
                        "Master: not merging. Preparing for a new run to override..."
                    )
                self.reset()
                logger.info("Master: reset finished")
        finally:
            self.stop()

            if self.robot == "g1":
                self.hand_shm.close()
                self.hand_shm.unlink()
            logger.info("Master: exited")



    def get_ik_observation(self, record=True):
        rpy = self.rpy

        # if record:
        #     self.target_yaw += self.vyaw * self.dt

        #     dyaw = rpy[2] - self.yaw_offset - self.target_yaw
        #     # dyaw = -self.vyaw
        #     dyaw = np.remainder(dyaw + np.pi, 2 * np.pi) - np.pi
        #     if self._in_place_stand_flag:
        #         dyaw = 0.0
            
        #     self.dyaw = dyaw

        # if not hasattr(self, "last_vyaw"):
        #     self.last_vyaw = 0.0

        # # 如果上一帧在旋转，这一帧停止旋转 → 触发 reset
        # turn_stopped = (abs(self.last_vyaw) > 0.05) and (abs(self.vyaw) < 0.05)
        # if turn_stopped:
        #     print("last_vyaw, current vyaw:", self.last_vyaw, self.vyaw)

        # if self._idx == 10*50:
        #     self.reset_yaw_offset = True

        # if self._idx > 10*50 and self._idx < 13 * 50:
        #     self.vyaw = -0.524
        # elif self._idx > 13 * 50 and self._idx < 26 * 50:
        #     self.vx = 0.35
        # elif self._idx > 26 * 50 and self._idx < 29 * 50:
        #     self.vyaw = 0.3
        
        # 如果上一帧在旋转，这一帧停止旋转 → 触发 reset
        # turn_stopped = (abs(self.last_vyaw) > 0.05) and (abs(self.vyaw) < 0.05)

        # self._idx += 1
        # self.last_vyaw = self.vyaw
        


        if record:
            self.target_yaw += self.vyaw * self.dt
            
            # if turn_stopped:
            #     # reset to align IMU yaw
            #     print("turn stopped, current_yaw:", self.target_yaw)
            #     self.target_yaw = self.rpy[2] - self.yaw_offset
            #     print("target_yaw reset to:", self.target_yaw)
            #     print("rpy[2]:", self.rpy[2], "yaw_offset:", self.yaw_offset)

            # self.last_vyaw = self.vyaw

            # self.target_yaw += self.vyaw * self.dt

            dyaw = rpy[2] - self.yaw_offset - self.target_yaw
            dyaw = np.remainder(dyaw + np.pi, 2 * np.pi) - np.pi


            if self._in_place_stand_flag:
                dyaw = 0.0

            self.dyaw = dyaw
        
        else:
            # self.last_vyaw = self.vyaw
            # if turn_stopped or self._in_place_stand_flag:
            #     self.dyaw = 0
            # if turn_stopped:
            #     # reset to align IMU yaw
            #     self.target_yaw = self.rpy[2] - self.yaw_offset

            # self.last_vyaw = self.vyaw

            dyaw = rpy[2] - self.yaw_offset - self.target_yaw
            dyaw = np.remainder(dyaw + np.pi, 2 * np.pi) - np.pi
            if self._in_place_stand_flag:
                dyaw = 0.0

            self.dyaw = dyaw

            # if self._in_place_stand_flag:
            #     self.dyaw = 0.0



        obs_idx = np.r_[0:19, 22:26] 
        obs_dof_vel = self.velstate[obs_idx]
        obs_dof_vel[[4, 5, 10, 11, 13, 14]] = 0.0

        obs_dof_pos = self.motorstate[obs_idx]
        obs_default_dof_pos = self.default_dof_pos[obs_idx]

        obs_last_action = self.last_action[obs_idx]

        gait_obs = np.sin(self.gait_cycle * 2 * np.pi)

        adapter_input_np = np.concatenate([np.zeros(4), obs_dof_pos[15:]])

        adapter_input_np[0] = self.torso_height
        adapter_input_np[1] = self.torso_yaw
        adapter_input_np[2] = self.torso_pitch
        adapter_input_np[3] = self.torso_roll

        self.adapter_input = torch.tensor(adapter_input_np).to(self.device, dtype=torch.float32).unsqueeze(0)

        self.adapter_input = (self.adapter_input - self.input_mean) / (self.input_std + 1e-8)
        self.adapter_output = self.adapter(self.adapter_input.view(1, -1))
        self.adapter_output = self.adapter_output * self.output_std + self.output_mean

        obs_prop = np.concatenate([
                    self.ang_vel * self.scales_ang_vel,
                    rpy[:2],
                    (np.sin(self.dyaw),
                    np.cos(self.dyaw)),
                    (obs_dof_pos - obs_default_dof_pos),
                    obs_dof_vel * self.scales_dof_vel,
                    obs_last_action,
                    gait_obs,
                    self.adapter_output.cpu().numpy().squeeze(),
        ])

        obs_priv = np.zeros((self.n_priv, ))
        obs_hist = np.array(self.proprio_history_buf).flatten()

        obs_demo = self.demo_obs_template.copy()
        obs_demo[:self._n_demo_dof] = obs_dof_pos[15:]
        obs_demo[self._n_demo_dof] = self.vx
        obs_demo[self._n_demo_dof+1] = self.vy

        # Set standing flag FIRST before advancing gait
        self._in_place_stand_flag = (np.abs(self.vx) < 0.1) and (np.abs(self.vy) < 0.1) and (np.abs(self.vyaw) < 0.1)
        
        obs_demo[self._n_demo_dof+3] = self.torso_yaw
        obs_demo[self._n_demo_dof+4] = self.torso_pitch
        obs_demo[self._n_demo_dof+5] = self.torso_roll
        obs_demo[self._n_demo_dof+6:self._n_demo_dof+9] = self.torso_height

        self.proprio_history_buf.append(obs_prop)
        self.extra_history_buf.append(obs_prop)

        self.observation = np.concatenate((obs_prop, obs_demo, obs_priv, obs_hist))
        self.extra_hist = self.extra_history_buf

        self.body_ik.update_locomotion_state(
            qj=self.motorstate,
            dqj=self.velstate,
            quaternion=self.quat,
            omega=self.ang_vel,
            vx=self.vx,
            vy=self.vy,
            dyaw=self.vyaw,
            standing=self._in_place_stand_flag,
        )

        # In get_ik_observation(), replace the gait cycle block at the bottom:

        
        if self._in_place_stand_flag:
            # Hard-lock gait to standing pose, don't advance at all
            self.gait_cycle = np.array([0.25, 0.25])
        else:
            # Only advance gait when actually moving
            self.gait_cycle = np.remainder(self.gait_cycle + self.control_dt * self.gait_freq, 1.0)
            # Snap to walking phase if both feet were at stand position
            if (np.abs(self.gait_cycle[0] - 0.25) < 0.05) and (np.abs(self.gait_cycle[1] - 0.25) < 0.05):
                self.gait_cycle = np.array([0.25, 0.75])

        return self.observation, self.extra_hist

        




    def get_robot_data(self):
        motorstate = self.body_ctrl.get_current_motor_q()
        self.motorstate = motorstate
        velstate = self.body_ctrl.get_current_motor_dq()
        self.velstate = velstate
        logger.debug(f"motorstate f{motorstate}")

        # taustate = self.body_ctrl.get_current_motor_tau_est()
    
        # last_seven = taustate[-7:]
        
        # timestamp = time.time() - self.start_time
        # self.tau_writer.writerow([timestamp] + list(last_seven))

        controllerstate = self.body_ctrl.remote_controller
        lx = controllerstate.lx
        ly = controllerstate.ly
        rx = controllerstate.rx
        ry = controllerstate.ry
        buttons = controllerstate.button
        # print(f"Left stick: ({lx:.2f}, {ly:.2f}), Right stick: ({rx:.2f}, {ry:.2f})")
        if buttons[3]:  # KeyMap.A
            logger.warning("[E-STOP] Emergency stop button pressed! Triggering shutdown...")
            self.end_event.set()
            self.session_start_event.set()
            self.episode_kill_event.set()

        # self.vx = 0.5 * ly
        # self.vy = -0.5 * lx

        # self.vyaw = -0.5 * rx
        # if rx >= 0.2:
        #     self.vyaw = -0.25

        # elif rx <= -0.2:
        #     self.vyaw = 0.25
        
        # else:
        #     self.vyaw = 0

        def scale_vx(v):
            return 0 if abs(v) < 0.3 else 0.31 * (1 if v > 0 else -1)

        def scale_vy(v):
            # return 0 if abs(v) < 0.3 else 0.35 * (1 if v > 0 else -1)
            return 0 if abs(v) < 0.7 else 0.5 * (1 if v > 0 else -1)


        # --- vy & vyaw: 0 / ±0.25 ---
        def scale_vyaw(v):
            if abs(v) < 0.2:
                return 0
            return (0.3 if abs(v) < 0.5 else 0.5) * (1 if v > 0 else -1)
            # return 0 if abs(v) < 0.5 else 0.5 * (1 if v > 0 else -1)

        # apply mapping
        self.vx = scale_vx(ly)
        self.vy = scale_vy(-lx)
        self.vyaw = scale_vyaw(-rx)

        # self.target_yaw += self.vyaw * self.dt

        # print("self.yaw:", self.yaw)

        # print("in_place_stand_flag:", self._in_place_stand_flag)

        handstate = self.hand_ctrl.get_current_dual_hand_q()
        self.handstate = handstate
        if self.robot == "g1":
            hand_press_state = self.hand_ctrl.get_current_dual_hand_pressure()
            robot_sizes = G1_sizes

        imustate = self.body_ctrl.get_imu_data()
        self.imustate = imustate
        self.quat = np.array(imustate.quaternion, dtype=np.float32)
        self.imu_rpy = np.array(imustate.rpy, dtype=np.float32)
        self.rpy = quatToEuler(self.quat)
        # print("robot_yaw:", self.rpy[2])

        imu_yaw = self.rpy[2]

        if self.reset_yaw_offset:
            self.yaw_offset = imu_yaw
            self.reset_yaw_offset = False 

        self.ang_vel = np.array(imustate.gyroscope, dtype=np.float32)

        odomstate = self.body_ctrl.get_odom_data()
        self.odomstate = odomstate
        self.odom_pos = odomstate["position"]
        self.odom_vel = odomstate["velocity"]

        # self.torso_height = self.odom_pos[2]
        # self.torso_roll = self.rpy[0]
        # self.torso_pitch = self.rpy[1]
        # self.torso_yaw = self.rpy[2]


        # var_imu = dir(imustate)
        current_lr_arm_q = self.body_ctrl.get_current_dual_arm_q()
        current_lr_arm_dq = self.body_ctrl.get_current_dual_arm_dq()

        motor_state_size = robot_sizes.ARM_STATE_SIZE + robot_sizes.LEG_STATE_SIZE
        # with self.h1_lock:
        motor_start = 0
        hand_start = motor_start + motor_state_size
        quat_start = hand_start + robot_sizes.HAND_STATE_SIZE
        accel_start = quat_start + robot_sizes.IMU_QUATERNION_SIZE
        gyro_start = accel_start + robot_sizes.IMU_ACCELEROMETER_SIZE
        rpy_start = gyro_start + robot_sizes.IMU_GYROSCOPE_SIZE
        pos_start = rpy_start + robot_sizes.IMU_RPY_SIZE
        velocity_start = pos_start + robot_sizes.ODOM_POSITION_SIZE
        odom_rpy_start = velocity_start + robot_sizes.ODOM_VELOCITY_SIZE
        odom_quat_start = odom_rpy_start + robot_sizes.ODOM_RPY_SIZE
        odom_quat_end = odom_quat_start + robot_sizes.ODOM_QUATERNION_SIZE

        self.robot_shm_array[motor_start:hand_start] = motorstate[0:motor_state_size]
        self.robot_shm_array[hand_start:quat_start] = handstate
        self.robot_shm_array[quat_start:accel_start] = imustate.quaternion
        self.robot_shm_array[accel_start:gyro_start] = imustate.accelerometer
        self.robot_shm_array[gyro_start:rpy_start] = imustate.gyroscope
        self.robot_shm_array[rpy_start:pos_start] = imustate.rpy

        # self.robot_shm_array[pos_start:velocity_start] = odomstate["position"]
        # self.robot_shm_array[velocity_start:odom_rpy_start] = odomstate["velocity"]
        # self.robot_shm_array[odom_rpy_start:odom_quat_start] = odomstate["orientation_rpy"]
        # self.robot_shm_array[odom_quat_start:odom_quat_end] = odomstate["orientation_quaternion"]

        if self.robot == "g1":
            # press_start = rpy_start + robot_sizes.IMU_RPY_SIZE
            # self.robot_shm_array[rpy_start:press_start] = imustate.rpy
            self.robot_shm_array[pos_start:velocity_start] = odomstate["position"]
            self.robot_shm_array[velocity_start:odom_rpy_start] = odomstate["velocity"]
            self.robot_shm_array[odom_rpy_start:odom_quat_start] = odomstate[
                "orientation_rpy"
            ]
            self.robot_shm_array[odom_quat_start:odom_quat_end] = odomstate[
                "orientation_quaternion"
            ]

            self.robot_shm_array[
                odom_quat_end : odom_quat_end + robot_sizes.HAND_PRESS_SIZE
            ] = hand_press_state.flatten()

        # elif self.robot == "h1":
        #     self.robot_shm_array[rpy_start:] = imustate.rpy

        return current_lr_arm_q, current_lr_arm_dq

    def get_teleoperator_data(self):
        with self.teleop_lock:
            teleop_data = self.teleop_shm_array.copy()
        # logger.debug(f"Master: receving data : {teleop_data}")
        if np.all(teleop_data == 0):
            logger.debug(f"Master: not receving data yet: {teleop_data}")
            return False, None, None, None, None, None
        head_rmat = teleop_data[0:16].reshape(4, 4)
        left_pose = teleop_data[16:32].reshape(4, 4)
        right_pose = teleop_data[32:48].reshape(4, 4)
        left_qpos = teleop_data[48:55]
        right_qpos = teleop_data[55:62]
        return True, head_rmat, left_pose, right_pose, left_qpos, right_qpos

    def _session_init(self):
        if "dirname" not in self.shared_data:
            logger.error("Master: failed to get dirname")
            exit(-1)
        self.running = True
        self.ik_writer = IKDataWriter(self.shared_data["dirname"])
        logger.debug("Master: getting teleop shm name")


    def maintain_standing(self):
        logger.info("Master: Entering pre-run stabilization loop (maintain_standing)...")
        last_pd_target = None
        self.episode_kill_event.set()
        while not self.end_event.is_set():
            # print("end_event set")
            self.episode_kill_event.wait()
            # print("get kill event")
            while self.episode_kill_event.is_set():
                try:
                    start_time = time.time()
                    # print("kill event get True")
                    current_lr_arm_q, current_lr_arm_dq = self.get_robot_data()
                    self.torso_height = 0.75
                    self.torso_roll = 0.0
                    self.torso_pitch = 0.0
                    self.torso_yaw = 0.0
                    # print("rpy:", self.torso_roll, self.torso_pitch, self.torso_yaw)
                    # print("height:", self.torso_height)
                    self.get_ik_observation()

                    self._idx = 0

                    # print("observation:", self.observation)
                    # print("extra_history:", self.extra_hist)

                    pd_target, pd_tauff, raw_action = self.body_ik.solve_whole_body_ik(
                        left_wrist=None,
                        right_wrist=None,
                        current_lr_arm_q=current_lr_arm_q,
                        current_lr_arm_dq=current_lr_arm_dq,
                        observation=self.observation,
                        extra_hist=self.extra_hist,
                        is_teleop=False
                    )

                    self.last_action = np.concatenate([raw_action.copy(), (self.motorstate - self.default_dof_pos)[15:] / self.action_scale])
                    

                    # print("pd_target:", pd_target)

                    # pd_tauff = np.zeros(29)

                    ok = self.safelySetMotor(pd_target, last_pd_target, pd_tauff)
                    if ok:
                        last_pd_target = pd_target
                    else:
                        continue

                    end_time = time.time()

                    # print("loop time:",end_time-start_time)

                except Exception as e:
                    logger.error(f"[maintain_standing] error: {e}")
                    traceback.print_exc()
                    time.sleep(0.05)
                    continue

                time.sleep(0.02)

        logger.info("Master: Standing stabilization loop exited.")




    def run_session(self):
        self._session_init()
        last_pd_target = None
        logger.debug("Master: waiting for kill event")
        # self.arm_ctrl.set_weight_to_1()
        self.reset_yaw_offset = False
        self.target_yaw = 0.0  
        self.dyaw = 0.0 
        self.vx = 0.0 
        self.vy = 0.0
        self.vyaw = 0.0
        if self.avp_locomotion_enabled and self.reset_avp_calibration_on_start:
            self.avp_origin_pos = None
            self.avp_origin_yaw = None
            self.prev_avp_pos = None
            self.prev_avp_time = None
        
        is_first_frame = True
        while not self.episode_kill_event.is_set():
            start_time = time.time()
            logger.debug("Master: looping")
            if is_first_frame:
                self.reset_yaw_offset = True
                is_first_frame = False
            current_lr_arm_q, current_lr_arm_dq = self.get_robot_data()
            motor_time = (
                time.time()
            )  # TODO: might be late here/ consider puting it before getmotorstate


            get_tv_success, head_rmat, left_pose, right_pose, left_qpos, right_qpos = (
                self.get_teleoperator_data()
            )
            # logger.debug("Master: got teleop ddata")

            # self.arm_ctrl.gradually_increase_weight_to_1()
            if not get_tv_success:
                if self.avp_locomotion_enabled:
                    self.vx = self.vy = self.vyaw = 0.0
                continue
            
            current_h = self.torso_height
            current_rpy = np.array([self.torso_roll, self.torso_pitch, self.torso_yaw], dtype=np.float64)

            # new_h, new_rpy = self.body_ik.solve_lower_ik(
            #     self.motorstate, self.odom_pos, self.quat, left_pose, right_pose, head_rmat, current_h, current_rpy
            # )

            continuous_rot = Rotation.from_euler('xyz', [current_rpy[0], current_rpy[1], current_rpy[2]])
            continuous_quat_xyzw = continuous_rot.as_quat()  # [x, y, z, w]
            continuous_quat_wxyz = np.array([
                continuous_quat_xyzw[3],  # w
                continuous_quat_xyzw[0],  # x
                continuous_quat_xyzw[1],  # y
                continuous_quat_xyzw[2]   # z
            ])

            if self.avp_locomotion_enabled:
                self.update_avp_locomotion_command(head_rmat)
                self.torso_height = 0.75
                self.torso_roll = 0.0
                self.torso_pitch = 0.0
                self.torso_yaw = 0.0
                new_h = self.torso_height
                new_rpy = np.array([self.torso_roll, self.torso_pitch, self.torso_yaw], dtype=np.float64)
            else:
                new_h, new_rpy = self.body_ik.solve_lower_ik(
                    self.motorstate, self.odom_pos, continuous_quat_wxyz,
                    left_pose, right_pose, head_rmat, current_h, current_rpy
                )
                self.torso_height = new_h
                self.torso_roll = new_rpy[0]
                self.torso_pitch = new_rpy[1]
                self.torso_yaw = new_rpy[2]



            self.get_ik_observation()

            pd_target, pd_tauff, raw_action = self.body_ik.solve_whole_body_ik(left_pose, right_pose, current_lr_arm_q, current_lr_arm_dq, self.observation, self.extra_hist)

            self.last_action = np.concatenate([raw_action.copy(), (self.motorstate - self.default_dof_pos)[15:] / self.action_scale])

            vx = self.vx
            vy = self.vy
            vyaw = self.vyaw

            dyaw = self.dyaw

            target_yaw = self.target_yaw



            ik_time = time.time()

            # logger.debug(f"Master: moving motor {sol_q}")
            if self.safelySetMotor(pd_target, last_pd_target, pd_tauff):
                last_pd_target = pd_target
            else:
                continue

            left_hand_cmd = None
            right_hand_cmd = None
            left_hand_closed = None
            right_hand_closed = None
            left_hand_signal = None
            right_hand_signal = None

            if self.robot == "h1":
                self.setHandMotors(right_qpos, left_qpos)
            elif self.robot == "g1":
                if self.hand_type == "dex1" and self.dex1_control_mode == "gesture_open_close":
                    left_signal = self._fist_signal_from_qpos(left_qpos)
                    right_signal = self._fist_signal_from_qpos(right_qpos)
                    self._left_hand_closed = self._is_hand_closed_from_qpos(
                        left_qpos, self._left_hand_closed, is_left=True
                    )
                    
                    self._right_hand_closed = self._is_hand_closed_from_qpos(
                        right_qpos, self._right_hand_closed, is_left=False
                    )
                    left_cmd_q = self.dex1_close_q if self._left_hand_closed else self.dex1_open_q
                    right_cmd_q = self.dex1_close_q if self._right_hand_closed else self.dex1_open_q
                    left_hand_cmd = left_cmd_q
                    right_hand_cmd = right_cmd_q
                    left_hand_closed = self._left_hand_closed
                    right_hand_closed = self._right_hand_closed
                    left_hand_signal = left_signal
                    right_hand_signal = right_signal
                    self._maybe_print_dex1_debug(
                        left_signal=left_signal,
                        right_signal=right_signal,
                        left_cmd_q=left_cmd_q,
                        right_cmd_q=right_cmd_q,
                    )
                    self.hand_ctrl.ctrl_open_close(
                        left_is_closed=self._left_hand_closed,
                        right_is_closed=self._right_hand_closed,
                    )
                else:
                    with self.dual_hand_data_lock:
                        self.hand_shm_array[0:7] = left_qpos
                        self.hand_shm_array[7:14] = right_qpos

            # logger.debug("Master: writing data")
            # logger.debug(f"Master: head_rmat: {head_rmat}")
            self.ik_writer.write_data(
                right_qpos,
                left_qpos,
                motor_time,
                ik_time,
                pd_target,
                pd_tauff,
                head_rmat,
                left_pose,
                right_pose,
                new_h,
                new_rpy,
                vx,
                vy,
                vyaw,
                dyaw,
                target_yaw,
                left_hand_cmd,
                right_hand_cmd,
                left_hand_closed,
                right_hand_closed,
                left_hand_signal,
                right_hand_signal,
            )

            end_time = time.time()

            loop_time = end_time - start_time
            delta_time = CONTROL_DELAY - loop_time
            if delta_time > 0:
                time.sleep(delta_time)
            else:
                print("Loop time takes too much:", loop_time)

            # time.sleep(0.005)
        # self.arm_ctrl.gradually_set_weight_to_0()

    def stop(self):
        self.running = False
        if self.merge_proc is not None and self.merge_proc.is_alive():
            logger.debug("Master: Waiting for merge process to complete...")
            self.merge_proc.join(timeout=10)
            if self.merge_proc.is_alive():
                logger.warning(
                    "Master: Merge process did not complete in time, terminating"
                )
                self.merge_proc.terminate()

        logger.debug("Master: shutting down h1 contorllers...")
        self.body_ctrl.shutdown()
        self.hand_ctrl.shutdown()
        logger.debug("Master: h1 controlleers shutdown")
        logger.info("Master: Stopping all threads ended!")

    def reset(self):
        logger.info("Master: Resetting RobotTaskmaster...")
        if self.running:
            self.stop()
        logger.info("Master: Clearing stop event...")
        # self.kill_event.clear()  # TODO: create a new one?

        self.hand_ctrl.reset()
        self.body_ctrl.reset()
        self.first = True
        self.running = False

        self.robot_shm_array[:] = 0

        self.ik_writer = IKDataWriter(self.shared_data["dirname"])

        # if hasattr(self, 'tau_file'):
        #     self.tau_file.close()
        #     print(f"Tau data saved to {self.tau_log_path}")

        logger.info("RobotTaskmaster has been reset and is ready to start again.")

    def merge_data(self):
        if self.ik_writer is not None:
            self.ik_writer.close()

        if self.merge_proc is not None and self.merge_proc.is_alive():
            logger.debug(
                "Master: Previous merge process still running, not starting a new one"
            )
            return

        def merge_process():
            merger = DataMerger(self.shared_data["dirname"])
            merger.merge_json()

        self.merge_proc = Process(target=merge_process)
        self.merge_proc.daemon = True
        self.merge_proc.start()
        logger.debug("Master: Started merge process in background")

    def delete_last_data(self):
        # TODO: auto delete
        with open(self.shared_data["dirname"] + "/failed", "w"):
            pass

    def ctrl_whole_body(self, pred_action): # TODO: this is just a simple refactor. need to later refactor this out to RoboControllers
        """
        pred_action: np.array of shape (32,)
        """
        arm_poseList = pred_action[:14]
        hand_poseList = pred_action[14:28]
        current_lr_arm_q, current_lr_arm_dq = self.get_robot_data()
        self.torso_roll = pred_action[28]
        self.torso_pitch = pred_action[29]
        self.torso_yaw = pred_action[30]
        self.torso_height = pred_action[31]

        print("predicted torso r, p, y, h:", pred_action[28], pred_action[29], pred_action[30], pred_action[31])
        self.get_ik_observation()
        pd_target, pd_tauff, raw_action = self.body_ik.solve_whole_body_ik(
            left_wrist=None,
            right_wrist=None,
            current_lr_arm_q=current_lr_arm_q,
            current_lr_arm_dq=current_lr_arm_dq,
            observation=self.observation,
            extra_hist=self.extra_hist,
            is_teleop=False
        )
        self.last_action = np.concatenate([raw_action.copy(), (self.motorstate - self.default_dof_pos)[15:] / self.action_scale])
        pd_target[15:] = arm_poseList
        pd_tauff[15:] = self.get_tauer(np.array(arm_poseList))

        with self.dual_hand_data_lock:
            self.hand_shm_array[:] = hand_poseList

        self.body_ctrl.ctrl_whole_body(pd_target[15:], pd_tauff[15:], pd_target[:15], pd_tauff[:15])
