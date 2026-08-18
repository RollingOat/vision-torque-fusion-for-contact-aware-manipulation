"""
Script for running a trained policy on a real robot.

This script loads a trained policy checkpoint and runs it to generate actions
based on real-time observations. Unlike run_trained_agent.py, this script is
designed for real robot deployment and excludes all simulation-specific code.

Args:
    agent (str): path to saved checkpoint pth file

    horizon (int): maximum number of steps for policy execution

    robot_ip (str): IP address of the UR5e robot

    save_output (bool): if True, save rollout data to <agent_parent_folder>/rollout.hdf5

    seed (int): if provided, set seed for policy

Example usage:

    python run_policy_real_robot.py --agent /path/to/model.pth --robot_ip 10.125.145.89 --horizon 400
"""
import argparse
import json
import numpy as np
import os
import time
import h5py
import random
from copy import deepcopy
import cv2
import matplotlib.pyplot as plt

import torch

import robomimic
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.algo import RolloutPolicy

# Import UR5e robot environment
import sys
# sys.path.append(os.path.expanduser("~/robomimic_suite/ur_robot_control"))
# from ur5e_control.ur5e_robot import UR5eRobotEnv
from frankar3_control.franka_r3_env import FR3RobotEnv
from frankar3_control.franka_r3_env_batch import FR3RobotEnvBatch


def visualize_obs(obs, view_keys):
    """
    Visualize observation keys using OpenCV.
    
    Args:
        obs (dict): observation dictionary
        view_keys (list): list of keys to visualize
    """
    if view_keys is not None:
        for key in view_keys:
            if key in obs:
                data = obs[key]
                
                # Check if we should visualize this key
                is_image = "image" in key
                is_depth = "depth" in key
                
                if is_image or is_depth:
                    viz_img = data
                    
                    # Handle batch/time dimension if present: (B, H, W, C) -> take last frame
                    if len(viz_img.shape) == 4:
                        viz_img = viz_img[-1]
                        
                    if is_depth:
                             # Normalize depth for visualization [0, 255]
                             viz_img = (viz_img - np.min(viz_img)) / (np.max(viz_img) - np.min(viz_img) + 1e-6)
                             viz_img = (viz_img * 255).astype(np.uint8)
                    elif is_image:
                             # Assume RGB, convert to BGR for cv2
                             if viz_img.dtype != np.uint8:
                                  if np.max(viz_img) <= 1.0:
                                      viz_img = (viz_img * 255).astype(np.uint8)
                                  else:
                                      viz_img = viz_img.astype(np.uint8)
                             viz_img = cv2.cvtColor(viz_img, cv2.COLOR_RGB2BGR)

                    cv2.imshow(key, viz_img)
                    cv2.waitKey(1)

def save_rollout_to_hdf5(traj, output_path, is_success=False, rollout_idx=None):
    """
    Save rollout trajectory to HDF5 file.
    
    Args:
        traj (dict): trajectory dictionary with keys 'obs', 'actions'
        output_path (str): path to HDF5 file
    """
    # Handle file creation/opening
    if os.path.exists(output_path):
        mode = 'r+' # Read/write, file must exist
    else:
        mode = 'w'  # Create new file
    
    with h5py.File(output_path, mode) as f:
        # Ensure 'data' group exists
        if "data" not in f:
            data_grp = f.create_group("data")
        else:
            data_grp = f["data"]
        
        # Determine next demo index
        existing_demos = list(data_grp.keys())
        indices = []
        for k in existing_demos:
            if k.startswith("demo_"):
                try:
                    indices.append(int(k.split("_")[1]))
                except ValueError:
                    pass
        
        next_idx = max(indices) + 1 if indices else 0
        demo_key = f"demo_{next_idx}"
        
        # Create demo group
        demo_grp = data_grp.create_group(demo_key)
        
        # Add attributes
        # num_samples is required by robomimic
        actions_data = traj["actions"]
        demo_grp.attrs["num_samples"] = actions_data.shape[0]
        # Mark whether this rollout was successful and record rollout index if provided
        demo_grp.attrs["successful"] = bool(is_success)
        if rollout_idx is not None:
            demo_grp.attrs["rollout_idx"] = int(rollout_idx)
        
        # Save obs
        obs_grp = demo_grp.create_group("obs")
        for k, v in traj["obs"].items():
            obs_grp.create_dataset(k, data=v)
            
        # Save actions
        demo_grp.create_dataset("actions", data=actions_data)
        

def rollout(policy, env, horizon, view_keys=None, return_obs=False, rollout_idx=None, output_path=None):
    """
    Execute one rollout with the policy on the real robot.
    
    Args:
        policy (RolloutPolicy): loaded policy from checkpoint
        env (UR5eRobotEnv): robot environment
        horizon (int): maximum number of steps
        view_keys (list): list of observation keys to visualize
        return_obs (bool): if True, return full observation history - IGNORED IN FAVOR OF DIRECT SAVING IF OUTPUT_PATH IS SET
        output_path (str): if provided, save rollout to this path immediately upon completion (or failure/interruption) but ONLY if successful
                            and skip saving if rollout is marked as failure by user input
                            
    """
    # Start new episode
    policy.start_episode()

    # Get initial observation
    obs = env.reset()

    actions = []

    # Trajectory storage
    traj = dict(
        obs=[],
        actions=[],
    )

    try:
        for step in range(horizon):
            print(f"Step {step + 1}/{horizon}")

            # Visualize observations if requested
            visualize_obs(obs, view_keys)

            # preprocess operation is done inside policy
            # Get action from policy, action denormalization is done inside policy
            action = policy(ob=obs)
            print(f"Action: {action}")
            # for key in obs:
            #     if "ext_torque" in key:
            #         print(f"ext_torque ({key}): {obs[key][-1][-7:]}")

            # Store current observation before step
            if return_obs:
                traj["obs"].append(deepcopy(obs))

            # Execute action on robot and get next observation
            # if step % 8 == 0:
            next_obs = env.step(action)

            # Store data
            actions.append(action)

            if return_obs:
                traj["actions"].append(action)

            # Update observation
            obs = next_obs

    except KeyboardInterrupt:
        print("\nRollout interrupted by user (inside rollout). Collating partial trajectory...")
        # fall through to collate partial data and return it so caller can save it

    finally:
        if view_keys is not None:
            cv2.destroyAllWindows()

        stats = {
            "horizon": len(actions),
            "num_actions": len(actions),
        }

        if return_obs:
            # Collate trajectory
            collated_obs = {}
            if len(traj["obs"]) > 0:
                keys = traj["obs"][0].keys()
                for k in keys:
                    collated_obs[k] = np.array([t[k] for t in traj["obs"]])

            traj["obs"] = collated_obs
            traj["actions"] = np.array(traj["actions"]) if len(traj["actions"]) > 0 else np.array(actions)

            stats["traj"] = traj

        return stats


def run_policy_real_robot(args):
    """
    Run a trained policy for real robot control.
    
    Args:
        args: parsed command line arguments
    """
    # Derive output path from agent model location if save_output is set
    output_path = os.path.join(os.path.dirname(args.agent), "rollout.hdf5") if args.save_output else None

    # Load checkpoint
    ckpt_path = args.agent
    
    # Device
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    
    # Restore policy from checkpoint
    print(f"\nLoading policy from: {ckpt_path}")
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=ckpt_path, device=device, verbose=True)

    # print the key in the checkpoint dict
    print(f"Checkpoint keys: {list(ckpt_dict.keys())}")
    # Get config for horizon if not specified
    rollout_horizon = args.horizon
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
    if rollout_horizon is None:
        rollout_horizon = config.experiment.rollout.horizon
        print(f"Using horizon from checkpoint config: {rollout_horizon}")
    
    # Maybe set seed
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        print(f"Set random seed to: {args.seed}")

    # Get image shapes from checkpoint
    shape_meta = ckpt_dict.get("shape_metadata")
    if shape_meta is not None:
        # shape_meta["all_shapes"] is a dict mapping obs keys to their shapes
        # For image observations, shape is (C, H, W) after processing
        print("\nObservation shapes from checkpoint:")
        for obs_key, shape in shape_meta["all_shapes"].items():
            print(f"  {obs_key}: {shape}")
        
        # Extract image resolution from first image observation
        # Look for common image observation keys
        image_keys = ["agentview_image", "robot0_eye_in_hand_image", "image"]
        rgb_resolution = None
        for key in image_keys:
            if key in shape_meta["all_shapes"]:
                # Shape is (C, H, W), so extract (W, H) for cv2
                shape = shape_meta["all_shapes"][key]
                rgb_resolution = (shape[2], shape[1])  # (width, height)
                break
        
        if rgb_resolution is None:
            # Default fallback
            rgb_resolution = (224, 224)
            print(f"\nWarning: No image observations found in checkpoint, using default resolution {rgb_resolution}")
        else:
            print(f"\nUsing image resolution from checkpoint: {rgb_resolution}")
    else:
        rgb_resolution = (224, 224)
        print(f"\nWarning: No shape metadata in checkpoint, using default resolution {rgb_resolution}")
    
    # Initialize robot environment
    print(f"\nInitializing robot environment at {args.robot_ip}...")
    use_torque_history = not args.no_torque_history
    if args.batch_mode:
        print("Using batch execution mode (FR3RobotEnvBatch).")
        env = FR3RobotEnvBatch(robot_ip=args.robot_ip, ckpt_dict=ckpt_dict, config=config,
                               batch_mode=True, use_torque_history=use_torque_history)
    else:
        env = FR3RobotEnv(robot_ip=args.robot_ip, ckpt_dict=ckpt_dict, config=config,
                          use_torque_history=use_torque_history, pc_config_path=args.pc_config,
                          step_duration=args.step_duration,
                          payload_mass=args.payload_mass,
                          use_impedance=args.use_impedance)
    
    print("\n" + "="*50)
    print("Policy loaded and robot connected successfully")
    print("="*50)
    print(f"Horizon: {rollout_horizon}")
    if args.view_keys:
        print(f"Visualizing keys: {args.view_keys}")
    print("="*50 + "\n")
    
    # Execute rollouts with user confirmation

    initial_poses = []
    if args.dataset is not None:
        print(f"\nLoading initial poses from dataset: {args.dataset}")
        try:
            with h5py.File(args.dataset, "r") as f:
                demos = list(f["data"].keys())
                selected_demos = random.sample(demos, min(10, len(demos)))
                print(f"Selected demos for initial poses: {selected_demos}")
                
                for demo_key in selected_demos:
                    obs_group = f[f"data/{demo_key}/obs"]
                    if "robot0_eef_pos" in obs_group and "robot0_eef_quat" in obs_group:
                        initial_pos = obs_group["robot0_eef_pos"][0]
                        initial_quat = obs_group["robot0_eef_quat"][0]
                        initial_poses.append((initial_pos, initial_quat))
                    else:
                        print(f"Warning: 'robot0_eef_pos' or 'robot0_eef_quat' not found in demo {demo_key}")
        except Exception as e:
            print(f"Error loading dataset: {e}")
    
    if initial_poses:
        print(f"Loaded {len(initial_poses)} initial poses.")
    
    # Track success rate
    rollout_stats = {
        "success": 0,
        "total": 0
    }
    
    all_stats = []
    rollout_count = 0
    
    while True:
        # Ask user if ready to start rollout
        response = input(f"\nReady to start rollout {rollout_count + 1}? (y/n/q to quit): ").strip().lower()
        
        if response == 'q':
            break
        elif response != 'y':
            continue

        print(f"\n{'='*50}")

        print(f"Starting rollout {rollout_count + 1}")
        print(f"{'='*50}")
        
        stats = rollout(
            policy=policy,
            env=env,
            horizon=rollout_horizon,
            view_keys=args.view_keys,
            rollout_idx=rollout_count,
            return_obs=(output_path is not None),
            output_path=output_path,
        )
            
        # Ask for success
        while True:
            success_input = input("Was the rollout successful? (y/n): ").strip().lower()
            if success_input in ['y', 'n']:
                is_success = (success_input == 'y')
                break
            print("Invalid input. Please enter 'y' or 'n'.")
            
        # Open the gripper after getting the answer
        try:
            env.robot.open_gripper()
        except AttributeError:
            pass
        except Exception as e:
            print(f"[warn] open_gripper failed ({e}), reconnecting socket...")
            try:
                env.robot.reconnect()
                env.robot.open_gripper()
            except Exception as e2:
                print(f"[warn] open_gripper still failed after reconnect ({e2}), skipping.")
            
        rollout_stats["total"] += 1
        if is_success:
            rollout_stats["success"] += 1
            
        if output_path is not None and "traj" in stats:
            save_rollout_to_hdf5(stats["traj"], output_path, is_success=is_success, rollout_idx=rollout_count)


        print(f"Current Success Rate: {rollout_stats['success']}/{rollout_stats['total']} ({rollout_stats['success']/rollout_stats['total']*100:.1f}%)")
        
        if stats:
             all_stats.append(stats)
        rollout_count += 1
        print(f"\nRollout {rollout_count} completed.")
    
    # Print summary statistics if any rollouts were performed
    if rollout_stats["total"] > 0:
        print("\n" + "="*50)
        print(f"Completed {rollout_stats['total']} rollout(s)")
        print(f"Success Rate: {rollout_stats['success']}/{rollout_stats['total']} ({rollout_stats['success']/rollout_stats['total']*100:.1f}%)")
        print("="*50)

        avg_horizon = np.mean([s["horizon"] for s in all_stats])
        print(f"Average horizon: {avg_horizon:.2f}")
        print("="*50 + "\n")
    else:
        print("\nNo rollouts performed.\n")
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Path to trained model
    parser.add_argument(
        "--agent",
        type=str,
        default="/home/jiuzl/robomimic_suite/logs/diffusion_policy_franka/vision_only_depth/20260210235300/last.pth",
        help="path to saved checkpoint pth file",
    )
    
    # Robot IP address
    parser.add_argument(
        "--robot_ip",
        type=str,
        default="192.168.2.12",
        help="IP address of the robot",
    )
    
    # Maximum horizon of rollout
    parser.add_argument(
        "--horizon",
        type=int,
        default=600,
        help="(optional) maximum number of steps for policy execution, defaults to value in checkpoint config",
    )
    
    # Visualize observations
    parser.add_argument(
        "--view_keys",
        type=str,
        nargs='+',
        default=None,
        help="list of observation keys to visualize. If specified, will visualize each key in a separate window. 'image' keys displayed as RGB, 'depth' as grayscale.",
    )
    
    # Dataset for initial poses
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="(optional) path to dataset to load initial poses from",
    )
    
    # Seed for reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="(optional) set seed for policy",
    )
    
    # Save rollout output flag
    parser.add_argument(
        "--save_output",
        action="store_true",
        default=False,
        help="if set, save rollout data to <agent_parent_folder>/rollout.hdf5",
    )

    # Batch execution mode
    parser.add_argument(
        "--batch_mode",
        action="store_true",
        default=False,
        help="if set, use FR3RobotEnvBatch: buffer T_a actions and execute them as "
             "one CartesianWaypointMotion; gripper changes are handled asynchronously",
    )

    # Point-cloud config
    parser.add_argument(
        "--pc_config",
        type=str,
        default=None,
        help="(optional) path to pointcloud config JSON (e.g. pointcloud_config_water_bottle.json); "
             "required when agentview_pointcloud is in obs_keys",
    )

    # Step duration
    parser.add_argument(
        "--step_duration",
        type=float,
        default=0.6,
        help="duration in seconds for each Cartesian move during rollout (default: 0.8). "
             "Lower values = faster steps.",
    )

    parser.add_argument(
        "--use_impedance",
        action="store_true",
        default=False,
        help="use torque-based Cartesian impedance control instead of position control "
             "(stiffness: 600 N/m translational, 30 Nm/rad rotational)",
    )
    parser.add_argument(
        "--payload_mass",
        type=float,
        default=0.0,
        help="payload mass in kg (default: 0.0). When >0, set_load is called after gripper "
             "closes so libfranka compensates gravity for the held object.",
    )

    # Torque history mode
    parser.add_argument(
        "--no_torque_history",
        action="store_true",
        default=False,
        help="if set, return only the current joint-torque measurement (shape 7) for "
             "the 'ext_torque' observation key instead of the flattened history "
             "(shape T_hist*7); use this when the model was trained without torque history",
    )

    args = parser.parse_args()
    
    # Run policy on real robot
    run_policy_real_robot(args)
