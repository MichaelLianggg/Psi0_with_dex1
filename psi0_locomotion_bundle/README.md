# PSI0 locomotion migration bundle

This bundle contains the OpenWBT `loco_manip_gait` policy and the code/configuration
that define its inference contract. It targets the Unitree G1 29-DoF joint layout.

## Contents

- `ckpts/loco_manip_gait.onnx`: trained locomotion policy.
- `deploy/configs/g1_loco_manip_gait.yaml`: observation, action, gait and PD parameters.
- `deploy/helpers/policy_unified.py`: `LocoManipLowLevelPolicy` inference implementation.
- `deploy/helpers/gait_planner.py`: compatibility dependency imported by the policy.
- `deploy/helpers/rotation_helper.py`: compatibility dependency imported by the policy.
- `deploy/config.py`: YAML configuration loader.
- `reference/controller_openwbt.py`: reference only. Port `Controller_locomanip`, not the
  whole file, because the file also depends on OpenWBT joystick and Unitree SDK code.

## Runtime dependencies

Install `numpy`, `onnxruntime`, `PyYAML`, `torch`, and `scipy` if using the copied files
unchanged. `torch` and most of `scipy` can be removed after trimming unused legacy imports.

## Required PSI0 control contract

Run inference once every `0.02 s` (50 Hz). For every step PSI0 must provide:

1. `cmd`: 7 float32 values in this order:
   `[vx, vy, dyaw, walking_flag, torso_roll, torso_pitch, torso_yaw]`.
2. `gravity_orientation`: 3 float32 values in the trained body frame.
3. `omega`: 3 float32 body-frame angular velocities.
4. `qj`, `dqj`: 29 float32 joint values in exactly the YAML `dof_idx`/G1 order.

Use `Controller_locomanip.compute_loco_cmd()` from the reference file to map normalized
operator commands into the trained command ranges. The policy builds an 87-value frame,
keeps 10 frames of history, and sends an input of shape `(1, 870)` to ONNX.

The ONNX output has 15 actions. Convert it to target joint positions using
`action * action_scales[action_idx] + default_angles[action_idx]`, then place those targets
at `action_idx`. PSI0 must map these logical joints to its motor IDs and apply the YAML
position PD gains with its own safe actuator interface.

## Critical checks before hardware

- Confirm joint name, index, sign, zero position, and units for all 29 state joints.
- Confirm quaternion convention before computing gravity orientation.
- Confirm angular velocity is expressed in the same body frame used during training.
- Confirm policy output indices map to the intended 15 joints.
- First test with motors disabled/log-only, then simulation, then low-gain supported hardware.

Model SHA-256:

`9a9ef3fd8e22d60a7b4292719a86fba0058f0b73c9b838f58f569c4ff2890266`
