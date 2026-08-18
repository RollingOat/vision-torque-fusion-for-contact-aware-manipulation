# Vision-Torque Fusion for Contact-Aware Manipulation

This repository contains real-robot data processing, training, and deployment code for adaptive vision-torque fusion policies built on top of the open-source [robomimic](https://github.com/ARISE-Initiative/robomimic) framework.

The codebase extends robomimic with real-robot HDF5 preprocessing utilities, diffusion-policy variants for vision, torque, and point-cloud observations, and Franka R3 rollout scripts for contact-aware manipulation.

## Data Processing

Data-processing utilities are located in:

```bash
robomimic/scripts/data_processing
```

The expected raw data layout is usually:

```text
<INPUT_DIR>/
  synced_image_data.hdf5
  low_dim_data.hdf5
```

The main pipeline is:

1. Synchronize image observations and low-dimensional robot data by timestamp.
2. Optionally generate RGB-D point-cloud observations.
3. Convert synchronized data into robomimic-compatible HDF5 format with `obs`, `next_obs`, `actions`, and `mask/train`, `mask/valid` splits.

### One-Command Pipeline

Edit the configuration block in:

```bash
robomimic/scripts/data_processing/process_data.sh
```

Then run:

```bash
bash robomimic/scripts/data_processing/process_data.sh
```

The script writes:

```text
<OUTPUT_DIR>/robomimic_data_<task>.hdf5
```

### Manual Pipeline

Synchronize image and low-dimensional streams:

```bash
python robomimic/scripts/data_processing/sync_image_low_dim.py \
  --image-h5 /path/to/synced_image_data.hdf5 \
  --lowdim-h5 /path/to/low_dim_data.hdf5 \
  --output-h5 /path/to/synced_data_task.hdf5 \
  --ft-mode single_raw_ft \
  --skip-n 2 \
  --allow-missing
```

Useful options:

- `--exclude-demo-index 0 5 10`: skip demos by sorted zero-based index.
- `--ft-mode single_raw_ft`: use the nearest raw force/torque sample.
- `--ft-mode mean_raw_ft --ft-mean-window 30`: average recent force/torque samples.
- `--skip-n N`: keep every `N + 1` frame.
- `--pointcloud --calib <calib.json> --pc-config <config.json>`: generate `agentview_pointcloud` observations with points stored as `[x, y, z, r, g, b]`.

Convert synchronized data to robomimic format:

```bash
python robomimic/scripts/data_processing/synced_data_to_robotmimic.py \
  --input /path/to/synced_data_task.hdf5 \
  --out /path/to/robomimic_data_task.hdf5 \
  --resize_w 224 \
  --resize_h 224 \
  --history_len 10 \
  --train-percent 0.9 \
  --seed 1
```

The converter computes 7D relative actions:

```text
[delta_position(3), delta_rotation_axis_angle(3), gripper_open_close(1)]
```

Force and torque observations are padded with history so torque-conditioned policies can use recent contact information.

### Utility Scripts

- `visualize_synced_data.py`: create MP4 videos with image, force, torque, and end-effector overlays.
- `combine_dataset.py`: merge multiple robomimic HDF5 datasets and regenerate train/validation masks.
- `visualize_robomimic_dataset.py`: create per-demo videos from a robomimic dataset.
- `extract_agentview_images.py`, `extract_oak_images.py`: export image frames.
- `plot_joint_ext_torque.py`: plot external joint torque traces.
- `extract_torque.py`: inspect or extract torque observations.
- `remove_demo.py`: remove selected demos from an HDF5 file.
- `inspect_hdf5_mask.py`: inspect train/validation masks.
- `hdf5_pointcloud_viewer.py`: inspect point-cloud observations.
- `weight_compensation.py`: estimate payload, force bias, and torque bias parameters.

Example visualization:

```bash
python robomimic/scripts/data_processing/visualize_synced_data.py \
  /path/to/robomimic_data_task.hdf5 \
  --out_dir /path/to/videos \
  --fps 30 \
  --image-key agentview_image
```

## Training

Real-robot training uses:

```bash
robomimic/scripts/train_real_robot.py
```

Example:

```bash
python robomimic/scripts/train_real_robot.py \
  --config robomimic/exps/templates/water_bottle/diffusion_policy_vision_torque_gating_simplevec.json \
  --dataset /path/to/robomimic_data_water_bottle.hdf5 \
  --name water_bottle_vision_torque_gating
```

Common options:

- `--config <json>`: load a full experiment config.
- `--algo <name>`: use a default algorithm config when `--config` is omitted.
- `--dataset <hdf5>`: override the dataset path in the config.
- `--name <experiment_name>`: override the experiment name.
- `--debug`: run a short smoke test.
- `--resume`: resume from the latest checkpoint.

The training script:

- reads observation and action shapes from the HDF5 dataset;
- uses dummy `RealRobot` metadata when simulator metadata is absent;
- disables simulation rollouts;
- uses the dataset `mask/train` and `mask/valid` splits;
- saves configured checkpoints plus `last.pth` and `last_bak.pth`.

## Real-Robot Inference

Real-robot inference uses:

```bash
robomimic/scripts/run_policy_real_robot.py
```

Basic command:

```bash
python robomimic/scripts/run_policy_real_robot.py \
  --agent /path/to/last.pth \
  --robot_ip 192.168.2.12 \
  --horizon 600
```

For point-cloud policies:

```bash
python robomimic/scripts/run_policy_real_robot.py \
  --agent /path/to/last.pth \
  --robot_ip 192.168.2.12 \
  --horizon 600 \
  --pc_config robomimic/scripts/data_processing/pointcloud_config_water_bottle.json
```

Useful options:

- `--view_keys agentview_image agentview_depth`: visualize observations live.
- `--dataset /path/to/robomimic_data.hdf5`: sample initial poses from an existing dataset.
- `--seed 1`: set NumPy and PyTorch seeds.
- `--save_output`: save rollout trajectories to `rollout.hdf5` next to the checkpoint.
- `--batch_mode`: use `FR3RobotEnvBatch`.
- `--step_duration 0.6`: set Cartesian step duration.
- `--use_impedance`: use torque-based Cartesian impedance control.
- `--payload_mass <kg>`: set payload mass for gravity compensation.
- `--no_torque_history`: use only the current torque vector instead of flattened torque history.

The script prompts before each rollout, executes the policy, asks whether the rollout succeeded, opens the gripper, and reports the running success rate.

The inference script depends on `frankar3_control.franka_r3_env` and `frankar3_control.franka_r3_env_batch`, so the Franka R3 control package must be available in the Python environment.

## Acknowledgment and Citation

This repository is based on the open-source robomimic framework. Please acknowledge and cite robomimic according to the upstream project instructions when using robomimic code.

If you find the vision-torque fusion methods, real-robot data pipeline, training code, or deployment code from this repository helpful, please cite:

```bibtex
@article{lei2026learning,
  title={Learning when to see and when to feel: Adaptive vision-torque fusion for contact-aware manipulation},
  author={Lei, Jiuzhou and Liu, Chang and She, Yu and Liang, Xiao and Zheng, Minghui},
  journal={arXiv preprint arXiv:2604.01414},
  year={2026}
}
```
