import numpy as np
import yaml
from pathlib import Path


class Config:

    def __init__(self, file_path) -> None:
        file_path = Path(file_path).resolve()
        with file_path.open("r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

            for key, value in config.items():
                setattr(self, key, value)
            policy_path = Path(self.policy_path)
            if not policy_path.is_absolute():
                # Configs live in deploy/configs while checkpoints live at bundle/ckpts.
                self.policy_path = str(file_path.parents[2] / policy_path)
            self.simulation_dt = self.control_dt / self.control_decimation
            self.kps = np.array(config["kps"], dtype=np.float32)
            self.kds = np.array(config["kds"], dtype=np.float32)
            self.default_angles = np.array(config["default_angles"], dtype=np.float32)

            self.num_obs = config["num_obs"]
            self.num_obs_history = config.get("num_obs_history", 1)
            self.num_actions = config["num_actions"]

            # self.init_angles = np.array(config["init_angles"], dtype=np.float32)

            self.cmd_scale = np.array(config["cmd_scale"], dtype=np.float32) if "cmd_scale" in config else None
            self.action_scales = (
                np.array(config["action_scales"], dtype=np.float32) if "action_scales" in config else None
            )

            self.max_cmd = np.array(config["max_cmd"], dtype=np.float32) if "max_cmd" in config else None
            self.cmd_debug = np.array(config["cmd_debug"], dtype=np.float32) if "cmd_debug" in config else None
            self.cmd_clip = np.array(config["cmd_clip"], dtype=np.float32) if "cmd_clip" in config else None
            # gait information
            if "gait_parameters" in config:
                self.gait_parameters = {}
                for key in config["gait_parameters"]:
                    self.gait_parameters[key] = config["gait_parameters"][key]
            else:
                self.gait_parameters = None
