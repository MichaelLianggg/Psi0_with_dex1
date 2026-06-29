import time
import numpy as np
import onnxruntime as ort
import torch

from .gait_planner import BipedalGaitPlanner
from ..config import Config
from typing import TypedDict

from .rotation_helper import broadcast_quat_apply_np, broadcast_quat_multiply_np, quat_inv_np


class TaskDict(TypedDict):
    left_right_command: np.ndarray
    desired_pose: np.ndarray
    target_point: np.ndarray
    pose_reach_buf: np.ndarray
    target_point: np.ndarray
    gait_indices: np.ndarray
    clock_inputs: np.ndarray


class OdomInfo(TypedDict):
    root_pos: np.ndarray
    root_quat: np.ndarray


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load_policy(policy_path):
    # load policy
    if policy_path.endswith(".pt"):  # jit
        policy_type = "jit"
        policy = torch.jit.load(policy_path)
    elif policy_path.endswith(".onnx"):  # onnx
        policy_type = "onnx"
        policy = ort.InferenceSession(policy_path, providers=["CPUExecutionProvider"])
    else:
        raise NotImplementedError
    return policy_type, policy


class SquatLowLevelPolicy:

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.policy_type, self.policy_session = load_policy(cfg.policy_path)

        # buffer
        self._last_action = np.zeros(self.cfg.num_actions, dtype=np.float32)
        self.hidden_states = np.zeros([1, 1, 256], dtype=np.float32)

    def inference(self, cmd, gravity_orientation, omega, qj, dqj, upper_action=None):
        obs = self.compute_observation(cmd, gravity_orientation, omega, qj, dqj)
        if self.policy_type == "onnx":
            actions, self.hidden_states = self.policy_session.run(
                ["action", "output_hidden_states"],
                {
                    "obs": obs,
                    "input_hidden_states": self.hidden_states,
                },
            )
            action = actions[0].squeeze()
        else:
            raise NotImplementedError
        clip_actions = self.cfg.clip_actions
        action = np.clip(action, -clip_actions, clip_actions)
        self._last_action[:] = action.copy()
        assert action.shape[0] == self.cfg.num_actions
        # print(high_cmd[2:])
        if upper_action is not None:
            action = np.concatenate([action, upper_action])
        # print(high_cmd[2:])
        return obs, action, self.action_to_target_dof_pos(action)

    def compute_observation(self, cmd, gravity_orientation, omega, qj, dqj):
        default_angles_obs = self.cfg.default_angles[self.cfg.dof_idx]
        obs_cmd = cmd * self.cfg.cmd_scale
        obs_omega = omega * self.cfg.ang_vel_scale
        obs_qj = (qj - default_angles_obs) * self.cfg.dof_pos_scale
        obs_dqj = dqj * self.cfg.dof_vel_scale
        assert obs_qj.shape[0] == self.cfg.num_dof
        # update gait
        obs = np.concatenate([obs_cmd, gravity_orientation, obs_omega, obs_qj, obs_dqj, self._last_action])

        assert obs.shape[0] == self.cfg.num_obs
        clip_obs = self.cfg.clip_observations
        obs_buf = np.clip(obs, -clip_obs, clip_obs)
        obs_buf = obs_buf.astype(np.float32).reshape(1, -1)
        return obs_buf

    def action_to_target_dof_pos(self, action):
        action_scale = self.cfg.action_scale
        default_angles_action = self.cfg.default_angles[self.cfg.action_idx]
        target_dof_pos = action * action_scale + default_angles_action
        return target_dof_pos


class LocoLowLevelPolicy:

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.policy_type, self.policy_session = load_policy(cfg.policy_path)

        # buffer
        self._last_action = np.zeros(self.cfg.num_actions, dtype=np.float32)
        self.hidden_states = np.zeros([1, 1, 256], dtype=np.float32)

        self.gait_parameters = cfg.gait_parameters
        self.gait_planner = BipedalGaitPlanner(
            cfg.control_dt,
            self.gait_parameters["frequencies"],
            stance_ratio=self.gait_parameters["stance_ratio"],
            phase_offset=self.gait_parameters["phase_offset"],
        )

    def inference(self, cmd, gravity_orientation, omega, qj, dqj, upper_action=None):
        # breakpoint()
        obs = self.compute_observation(cmd, gravity_orientation, omega, qj, dqj)
        if self.policy_type == "onnx":
            actions, self.hidden_states = self.policy_session.run(
                ["action", "output_hidden_states"],
                {
                    "obs": obs,
                    "input_hidden_states": self.hidden_states,
                },
            )
            action = actions[0].squeeze()
        else:
            raise NotImplementedError
        # breakpoint()
        clip_actions = self.cfg.clip_actions
        action = np.clip(action, -clip_actions, clip_actions)
        self._last_action[:] = action.copy()
        assert action.shape[0] == self.cfg.num_actions
        # print(high_cmd[2:])
        if upper_action is not None:
            action = np.concatenate([action, upper_action])
        # print(high_cmd[2:])
        return obs, action, self.action_to_target_dof_pos(action)

    def compute_observation(self, cmd, gravity_orientation, omega, qj, dqj):
        default_angles_obs = self.cfg.default_angles[self.cfg.dof_idx]
        obs_cmd = cmd * self.cfg.cmd_scale
        obs_omega = omega * self.cfg.ang_vel_scale
        obs_qj = (qj - default_angles_obs) * self.cfg.dof_pos_scale
        obs_dqj = dqj * self.cfg.dof_vel_scale
        obs_clock = self.gait_planner.clock_inputs
        # print(obs_clock)
        obs = np.concatenate([obs_cmd, gravity_orientation, obs_omega, obs_qj, obs_dqj, self._last_action, obs_clock])

        assert obs_qj.shape[0] == self.cfg.num_dof
        assert obs.shape[0] == self.cfg.num_obs
        clip_obs = self.cfg.clip_observations
        obs_buf = np.clip(obs, -clip_obs, clip_obs)
        obs_buf = obs_buf.astype(np.float32).reshape(1, -1)
        return obs_buf

    def action_to_target_dof_pos(self, action):
        action_scale = self.cfg.action_scale
        default_angles_action = self.cfg.default_angles[self.cfg.action_idx]
        target_dof_pos = action * action_scale + default_angles_action
        return target_dof_pos


class LocoManipLowLevelPolicy:

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.policy_type, self.policy_session = load_policy(cfg.policy_path)

        # buffer
        self._last_action = np.zeros(self.cfg.num_actions, dtype=np.float32)
        self.hidden_states = np.zeros([1, 1, 256], dtype=np.float32)
        self.num_single_obs = self.cfg.num_obs
        self.current_obs_history = np.zeros((self.cfg.num_obs_history, self.num_single_obs), dtype=np.float32)
        self.first_run = True
        self.gait_parameters = cfg.gait_parameters
        # NOTE: gait_planner is kept only because the controller still calls
        # update_gait_phase() on it. The observation clock below does NOT use it; it
        # uses the internal phase accumulator so sim and real share one code path.
        self.gait_planner = BipedalGaitPlanner(
            cfg.control_dt,
            self.gait_parameters["frequencies"],
            stance_ratio=self.gait_parameters["stance_ratio"],
            phase_offset=self.gait_parameters["phase_offset"],
        )

        # --- Periodic gait clock -------------------------------------------------
        # During training the gait phase was read from mujoco's data.time. That
        # clock does not exist on the real robot, and we want ONE source of truth
        # shared by run_teleoperation_mujoco.py and run_teleoperation_real.py. Both
        # loops call this policy exactly once per control step (every control_dt),
        # so we integrate control_dt ourselves: this reproduces the training-time
        # sim clock identically in sim and on hardware.
        self.control_dt = float(cfg.control_dt)
        gp = self.gait_parameters or {}
        if "gait_period" in gp:
            self.gait_period = float(gp["gait_period"])
        elif gp.get("frequencies"):
            self.gait_period = 1.0 / float(gp["frequencies"])
        else:
            self.gait_period = 0.6
        self._phase_time = 0.0

        # Observation wiring (both optional, so older policies still load):
        #   use_clock_obs : append the [sin, cos] gait clock (2 dims) to the obs.
        #   cmd_obs_idx   : which command dims enter the obs. The gait policy uses
        #                   the 6 continuous commands (the walking/standing flag is
        #                   dropped; walking is gated by command velocity instead).
        self.use_clock_obs = bool(getattr(cfg, "use_clock_obs", False))
        cmd_obs_idx = getattr(cfg, "cmd_obs_idx", None)
        self.cmd_obs_idx = (
            np.asarray(cmd_obs_idx, dtype=np.int64) if cmd_obs_idx is not None else None
        )

    def reset(self):
        """Clear transient state so a fresh locomotion bout starts clean.

        Optional: call when (re)entering locomotion if you want the gait phase and
        observation history to restart from zero rather than free-run.
        """
        self._phase_time = 0.0
        self._last_action[:] = 0.0
        self.current_obs_history[:] = 0.0
        self.first_run = True

    def inference(self, cmd, gravity_orientation, omega, qj, dqj):
        # breakpoint()
        obs = self.compute_observation(cmd, gravity_orientation, omega, qj, dqj)
        if self.policy_type == "onnx":
            actions = self.policy_session.run(None, {"obs": obs})[0]
            action = actions[0].squeeze()
        else:
            raise NotImplementedError
        # breakpoint()
        clip_actions = self.cfg.clip_actions
        action = np.clip(action, -clip_actions, clip_actions)
        self._last_action[:] = action.copy()
        assert action.shape[0] == self.cfg.num_actions
        # print(high_cmd[2:])
        return obs, action, self.action_to_target_dof_pos(action)

    def compute_observation(self, cmd, gravity_orientation, omega, qj, dqj):
        default_angles_obs = self.cfg.default_angles[self.cfg.dof_idx]
        cmd = np.asarray(cmd, dtype=np.float32)
        cmd_in_obs = cmd if self.cmd_obs_idx is None else cmd[self.cmd_obs_idx]
        obs_cmd = cmd_in_obs * self.cfg.cmd_scale
        obs_omega = omega * self.cfg.ang_vel_scale
        obs_qj = (qj - default_angles_obs) * self.cfg.dof_pos_scale
        obs_dqj = dqj * self.cfg.dof_vel_scale

        obs_terms = [obs_omega, gravity_orientation, obs_cmd, obs_qj, obs_dqj, self._last_action]
        if self.use_clock_obs:
            # Advance the gait phase by one control step, then build the [sin, cos]
            # clock. The phase free-runs (like the training sim clock); the obs is
            # zeroed while standing -- walking is gated by command velocity, which
            # matches how the policy was trained (no walking/standing flag).
            self._phase_time += self.control_dt
            is_walking = (np.linalg.norm(cmd[:2]) >= 0.1) or (abs(cmd[2]) >= 0.1)
            obs_terms.append(self._clock() * np.float32(is_walking))

        current_obs = np.concatenate(obs_terms)
        expected_obs_dim = self.cfg.num_obs * self.cfg.num_obs_history
        assert current_obs.shape[0] == self.cfg.num_obs, (
            f"per-frame obs is {current_obs.shape[0]} but config num_obs="
            f"{self.cfg.num_obs} (use_clock_obs={self.use_clock_obs}, "
            f"cmd dims in obs={obs_cmd.shape[0]})"
        )
        assert obs_qj.shape[0] == self.cfg.num_dof

        if self.first_run:
            self.current_obs_history[:] = current_obs.reshape(1, -1)
            self.first_run = False
        else:
            self.current_obs_history = np.concatenate(
                (self.current_obs_history[1:], current_obs.reshape(1, -1)), axis=0
            )
        
        obs = self.current_obs_history.reshape(1, -1).astype(np.float32)

        assert obs.shape[1] == expected_obs_dim
        clip_obs = self.cfg.clip_observations
        obs_buf = np.clip(obs, -clip_obs, clip_obs)
        obs_buf = obs_buf.astype(np.float32).reshape(1, -1)
        return obs_buf

    def action_to_target_dof_pos(self, action):
        default_angles_action = self.cfg.default_angles[self.cfg.action_idx]
        if self.cfg.action_scales is not None:
            action_scale = self.cfg.action_scales[self.cfg.action_idx]
        else:
            action_scale = self.cfg.action_scale
        target_dof_pos = action * action_scale + default_angles_action
        return target_dof_pos

    def _get_phase(self):
        # Normalized gait phase in [0, 1). _phase_time is integrated from control_dt
        # in compute_observation, so this is identical in sim and on the real robot
        # (replaces the old, sim-only self.data.time).
        return np.float32(np.fmod(self._phase_time, self.gait_period) / self.gait_period)

    def _clock(self):
        phase = self._get_phase()
        return np.array(
            [
                np.sin(phase * 2.0 * np.pi),
                np.cos(phase * 2.0 * np.pi),
            ],
            dtype=np.float32,
        )
