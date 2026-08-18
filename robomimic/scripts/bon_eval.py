"""
bon_eval.py — Same-classifier **Best-of-N** evaluation of a *local* robomimic
diffusion-policy checkpoint on the real Franka FR3.

This is the Best-of-N analogue of ``dp_eval.py``. It reuses all of dp_eval's
robot/camera/recording infrastructure (``FR3EvalEnv``, ``FrameProducer``,
``VideoRecorder``, ``KeyListener``, ``RolloutSaver`` …) and only replaces the
action-selection logic with the same-classifier Best-of-N steering described in
``behavior_uncloning_exp/BestOfNExp_README.md``:

At every action-chunk replan (i.e. whenever the 8-action execution queue empties):

  1. encode the current observation ONCE with the unchanged mixed policy;
  2. sample ``N`` complete normalized action trajectories in one batched
     diffusion pass;
  3. denormalize all trajectories and score them with the same 3-way classifier
     used by MoRE;
  4. choose the candidate with the largest probability for the requested target
     mode;
  5. execute the standard 8-action slice (``naction[selected, 1:9]``) of the
     selected candidate.

The policy is NOT trained or edited. The image encoder is run once per replan
and its ``[1, D]`` conditioning is ``expand(N, -1)``'d across candidates, so N
candidates cost one encoder pass and one batched diffusion pass.

Example::

    python bon_eval.py \\
        --agent ./realrobot_models/bottle_dp/foundation_3mode_ep96.pth \\
        --classifier ./realrobot_models/.../mc_classifier_3way_best.pth \\
        --target-mode right --num-candidates 8 \\
        --zmq-host localhost --zmq-port 5555 \\
        --max-steps 400 --save-dir ./eval_videos --log-dir ./bon_logs
"""

import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import robomimic.utils.tensor_utils as TensorUtils

# Reuse dp_eval's robot/camera/recording/classifier infrastructure verbatim so
# the two evaluation scripts stay in lock-step (same env action interpretation,
# same camera producer, same HDF5 schema, same classifier architecture).
import dp_eval
from dp_eval import (
    FR3EvalEnv,
    FrameProducer,
    VideoRecorder,
    KeyListener,
    RolloutSaver,
    MultiClassClf,
    prompt_line,
    show_policy_input,
    load_policy,
)


# Target-mode label <-> index mapping (must match the classifier's class order).
MODE_NAMES = ["left", "middle", "right"]
MODE_NAME_TO_ID = {"left": 0, "middle": 1, "right": 2}


# ---------------------------------------------------------------------------
# Fixed-asset integrity: SHA-256 of the checkpoints, logged once per run.
# ---------------------------------------------------------------------------
def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Classifier loader (BestOfNExp_README.md §3). Identical architecture to
# dp_eval.MultiClassClf; loaded with weights_only=False, eval + no-grad.
# ---------------------------------------------------------------------------
def load_mode_classifier(path: str, device: str):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    classifier = MultiClassClf(
        checkpoint["state_dim"],
        checkpoint["action_dim_flat"],
        checkpoint["progress_emb_dim"],
        checkpoint["hidden_dim"],
        checkpoint["n_classes"],
        checkpoint["dropout"],
    ).to(device)
    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier.eval()
    classifier.requires_grad_(False)
    return classifier, checkpoint


# ---------------------------------------------------------------------------
# Observation encoder — refactored from
# DiffusionPolicyUNet._get_action_trajectory so we run the (expensive) image
# encoder exactly once and obtain the [1, D] global conditioning vector. Reuses
# the algo's own obs preparation and encoder modules unchanged.
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_obs_cond(algo, obs_dict, goal_dict=None):
    """Return the global conditioning tensor [1, D] for a prepared obs dict."""
    assert not algo.nets.training
    nets = algo.nets
    if algo.ema is not None:
        nets = algo.ema.averaged_model

    inputs = {"obs": obs_dict, "goal": goal_dict}
    for k in algo.obs_shapes:
        # first two dimensions should be [B, T] for inputs
        if inputs["obs"][k].ndim - 1 == len(algo.obs_shapes[k]):
            inputs["obs"][k] = inputs["obs"][k].unsqueeze(1)
        assert inputs["obs"][k].ndim - 2 == len(algo.obs_shapes[k])
    obs_features = TensorUtils.time_distributed(
        inputs, nets["policy"]["obs_encoder"], inputs_as_kwargs=True
    )
    assert obs_features.ndim == 3  # [B, T, D]
    obs_cond = obs_features.flatten(start_dim=1)  # [1, To*D]
    return obs_cond


# ---------------------------------------------------------------------------
# Batched full-horizon sampler (BestOfNExp_README.md §4).
# ---------------------------------------------------------------------------
@torch.no_grad()
def denoise_n_candidates(algo, obs_cond, num_candidates):
    """Sample N full-horizon trajectories from one [1, D] conditioning vector.

    Returns:
        naction    (torch.Tensor): [N, Tp, Da] full prediction-horizon (what the
                   classifier was trained on).
        executable (torch.Tensor): [N, Ta, Da] standard executed slice
                   ``naction[:, To-1 : To-1+Ta]`` (indices 1:9 for To=2, Ta=8).
    """
    prediction_horizon = algo.algo_config.horizon.prediction_horizon   # 16
    observation_horizon = algo.algo_config.horizon.observation_horizon  # 2
    action_horizon = algo.algo_config.horizon.action_horizon           # 8
    action_dim = algo.ac_dim                                           # 8

    nets = algo.ema.averaged_model if algo.ema is not None else algo.nets

    # Do NOT re-encode N copies of the images: expand the single conditioning.
    repeated_cond = obs_cond.expand(num_candidates, -1)
    naction = torch.randn(
        (num_candidates, prediction_horizon, action_dim), device=algo.device
    )

    if algo.algo_config.ddpm.enabled:
        num_steps = algo.algo_config.ddpm.num_inference_timesteps
    elif algo.algo_config.ddim.enabled:
        num_steps = algo.algo_config.ddim.num_inference_timesteps
    else:
        raise ValueError("Neither DDPM nor DDIM is enabled")

    algo.noise_scheduler.set_timesteps(num_steps)
    for timestep in algo.noise_scheduler.timesteps:
        predicted_noise = nets["policy"]["noise_pred_net"](
            sample=naction,
            timestep=timestep,
            global_cond=repeated_cond,
        )
        naction = algo.noise_scheduler.step(
            model_output=predicted_noise,
            timestep=timestep,
            sample=naction,
        ).prev_sample

    start = observation_horizon - 1
    executable = naction[:, start:start + action_horizon]
    assert naction.shape == (num_candidates, prediction_horizon, action_dim)
    assert executable.shape == (num_candidates, action_horizon, action_dim)
    return naction, executable


# ---------------------------------------------------------------------------
# Best-of-N steering policy. Wraps a RolloutPolicy and owns an 8-action deque.
# Replans (encode -> sample N -> score -> select) only when the deque is empty;
# returns one *denormalized* raw action per control-step call.
# ---------------------------------------------------------------------------
class BestOfNSteering:
    def __init__(
        self,
        rollout_policy,
        classifier,
        clf_checkpoint,
        ckpt_dict,
        target_mode: int,
        num_candidates: int,
        expected_episode_actions: int,
        device: str,
    ):
        self.rollout_policy = rollout_policy
        self.algo = rollout_policy.policy  # DiffusionPolicyUNet
        self.classifier = classifier
        self.target_mode = int(target_mode)
        self.num_candidates = int(num_candidates)
        self.expected_episode_actions = int(expected_episode_actions)
        self.device = device

        self.n_classes = clf_checkpoint["n_classes"]
        self.action_dim_flat = clf_checkpoint["action_dim_flat"]  # 128
        self.label_names = MODE_NAMES if self.n_classes == 3 else ["L", "R"]
        assert 0 <= self.target_mode < self.n_classes, (
            f"target_mode {self.target_mode} out of range for "
            f"{self.n_classes}-way classifier"
        )

        # Action (de)normalization stats from the foundation checkpoint. The
        # policy emits normalized actions; the classifier and the robot both
        # need raw absolute joint/gripper actions.
        stats = ckpt_dict["action_normalization_stats"]["actions"]
        self.action_scale = torch.as_tensor(
            np.asarray(stats["scale"]), device=device, dtype=torch.float32
        ).reshape(1, 1, -1)   # [1, 1, Da]
        self.action_offset = torch.as_tensor(
            np.asarray(stats["offset"]), device=device, dtype=torch.float32
        ).reshape(1, 1, -1)   # [1, 1, Da]
        self.action_dim = self.action_scale.shape[-1]

        # Guard 1: Best-of-N denormalizes actions directly as (x*scale+offset),
        # exactly matching robomimic's unnormalize_dict for plain min-max/gaussian
        # actions. It does NOT replicate RolloutPolicy.__call__'s runtime action
        # conversions (e.g. rot_6d -> axis-angle), which also change dimensionality.
        # Fail loudly if the checkpoint uses such a format.
        action_config = self.algo.global_config.train.action_config
        for key in action_config:
            fmt = action_config[key].get("format", None)
            if fmt is not None:
                raise NotImplementedError(
                    f"Best-of-N action denormalization does not support action "
                    f"format {fmt!r} on key {key!r} (needs runtime conversion). "
                    f"This script assumes raw min-max actions "
                    f"(joint targets + gripper width)."
                )

        # Guard 2: the classifier scores the FULL prediction-horizon trajectory,
        # so its flat action dim must equal prediction_horizon * ac_dim.
        Tp = self.algo.algo_config.horizon.prediction_horizon
        expected_flat = Tp * self.action_dim
        if expected_flat != self.action_dim_flat:
            raise ValueError(
                f"classifier action_dim_flat={self.action_dim_flat} but policy "
                f"prediction_horizon*ac_dim={Tp}*{self.action_dim}="
                f"{expected_flat}; classifier and policy are incompatible."
            )

        # Per-episode state.
        self.action_deque = deque()
        self.previous_control_state = None
        self.executed_action_count = 0
        # Populated on each replan for the rollout loop to log.
        self.last_replan_info = None

    def reset(self):
        """Clear per-episode buffers. Call once at the start of every episode."""
        self.action_deque.clear()
        self.previous_control_state = None
        self.executed_action_count = 0
        self.last_replan_info = None

    # -- classifier state window (BestOfNExp_README.md §5) --------------------
    def _build_state_window(self, raw_obs):
        """Two consecutive control-step states [s_(t-1), s_t] as a [1, 16] tensor.

        Updates ``previous_control_state`` once per control-step call (including
        calls that only pop a queued action) so the next replan receives
        consecutive control-step states even across an 8-action gap.
        """
        joint = torch.as_tensor(
            np.asarray(raw_obs["robot0_joint_pos"]), device=self.device
        ).float().reshape(-1, 7)
        gripper = torch.as_tensor(
            np.asarray(raw_obs["robot0_gripper_qpos"]), device=self.device
        ).float().reshape(-1, 1)
        raw_states = torch.cat([joint, gripper], dim=-1)  # [T_available, 8]
        current_state = raw_states[-1]

        if raw_states.shape[0] >= 2:
            # Env already stacks the To=2 most recent consecutive frames.
            state_window = raw_states[-2:].reshape(1, -1)
        else:
            if self.previous_control_state is None:
                self.previous_control_state = current_state.clone()
            state_window = torch.cat(
                [self.previous_control_state, current_state], dim=0
            ).unsqueeze(0)

        # Update once per control step, after taking the snapshot above.
        self.previous_control_state = current_state.clone()
        assert state_window.shape[1] == 2 * self.action_dim
        return state_window

    # -- score N candidates and pick the best for the target mode ------------
    @torch.no_grad()
    def _choose_candidate(self, full_candidates_norm, state_window, progress):
        num_candidates = full_candidates_norm.shape[0]
        candidates_raw = full_candidates_norm * self.action_scale + self.action_offset
        action_flat = candidates_raw.reshape(num_candidates, -1).float()
        assert action_flat.shape[1] == self.action_dim_flat, (
            f"classifier expects action_dim_flat={self.action_dim_flat} but "
            f"candidate flat dim is {action_flat.shape[1]}"
        )
        repeated_state = state_window.expand(num_candidates, -1)
        progress_batch = torch.full(
            (num_candidates,), float(progress),
            device=full_candidates_norm.device, dtype=torch.float32,
        )
        logits = self.classifier(repeated_state, action_flat, progress_batch)
        probabilities = F.softmax(logits, dim=-1)
        selected = probabilities[:, self.target_mode].argmax().item()
        return int(selected), probabilities

    # -- one control step ----------------------------------------------------
    def __call__(self, raw_obs):
        """Return one raw (denormalized) action for the current control step."""
        # Update the classifier's two-frame window every control step, and grab
        # the window we'd use if this call triggers a replan.
        state_window = self._build_state_window(raw_obs)

        if len(self.action_deque) == 0:
            self._replan(raw_obs, state_window)

        action_raw = self.action_deque.popleft()
        self.executed_action_count += 1
        return action_raw

    @torch.no_grad()
    def _replan(self, raw_obs, state_window):
        t0 = time.time()

        # 1) encode the observation ONCE (image encoder runs a single time).
        prepared = self.rollout_policy._prepare_observation(raw_obs)
        obs_cond = encode_obs_cond(self.algo, prepared)  # [1, D]

        # 2) sample N full-horizon trajectories in one batched diffusion pass.
        full_naction, executable = denoise_n_candidates(
            self.algo, obs_cond, self.num_candidates
        )

        # 3) physical control-step progress (not the replan index).
        progress = min(
            self.executed_action_count / max(self.expected_episode_actions, 1), 1.0
        )

        # 4) score full trajectories and pick the best for the target mode.
        selected, probabilities = self._choose_candidate(
            full_naction, state_window, progress
        )

        # 5) denormalize the selected 8-step executable slice and enqueue it.
        selected_exec_norm = executable[selected]                    # [Ta, Da]
        selected_exec_raw = (
            selected_exec_norm * self.action_scale[0] + self.action_offset[0]
        )
        raw_np = selected_exec_raw.detach().cpu().numpy().astype(np.float32)

        # Safety dry-run: selected raw joint targets must be finite.
        if not np.all(np.isfinite(raw_np)):
            raise RuntimeError("Best-of-N produced non-finite raw action targets")

        self.action_deque.clear()
        for a in raw_np:
            self.action_deque.append(a)

        latency_ms = (time.time() - t0) * 1000.0
        target_probs = probabilities[:, self.target_mode].detach().cpu().numpy()
        self.last_replan_info = {
            "executed_action_count": int(self.executed_action_count),
            "progress": float(progress),
            "selected_candidate_index": int(selected),
            "selected_target_probability": float(target_probs[selected]),
            "all_candidate_target_probabilities": target_probs.tolist(),
            "selected_candidate_all_class_probabilities":
                probabilities[selected].detach().cpu().numpy().tolist(),
            "replan_latency_ms": float(latency_ms),
        }

        prob_str = " ".join(
            f"P({n})={p:.3f}"
            for n, p in zip(
                self.label_names,
                probabilities[selected].detach().cpu().numpy(),
            )
        )
        print(
            f"  [bon] replan @ exec={self.executed_action_count:3d} "
            f"prog={progress:.2f} N={self.num_candidates} "
            f"-> cand {selected} "
            f"P(target={self.label_names[self.target_mode]})="
            f"{target_probs[selected]:.3f}  [{prob_str}]  "
            f"{latency_ms:5.1f} ms"
        )


# ---------------------------------------------------------------------------
# Per-replan CSV logger (BestOfNExp_README.md §6).
# ---------------------------------------------------------------------------
class ReplanLogger:
    FIELDS = [
        "episode_id", "target_mode", "N", "executed_action_count", "progress",
        "selected_candidate_index", "selected_target_probability",
        "all_candidate_target_probabilities", "replan_latency_ms",
    ]

    def __init__(self, log_dir: str, run_meta: dict):
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(log_dir, f"bon_replans_{ts}.csv")
        self.meta_path = os.path.join(log_dir, f"bon_run_{ts}.json")
        with open(self.meta_path, "w") as f:
            json.dump(run_meta, f, indent=2)
        self._f = open(self.csv_path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
        self._w.writeheader()
        self._f.flush()
        print(f"[log] per-replan CSV -> {self.csv_path}")
        print(f"[log] run metadata   -> {self.meta_path}")

    def log(self, episode_id, target_mode, N, info: dict):
        self._w.writerow({
            "episode_id": episode_id,
            "target_mode": target_mode,
            "N": N,
            "executed_action_count": info["executed_action_count"],
            "progress": f"{info['progress']:.4f}",
            "selected_candidate_index": info["selected_candidate_index"],
            "selected_target_probability":
                f"{info['selected_target_probability']:.6f}",
            "all_candidate_target_probabilities":
                json.dumps(info["all_candidate_target_probabilities"]),
            "replan_latency_ms": f"{info['replan_latency_ms']:.3f}",
        })
        self._f.flush()

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Rollout loop (Best-of-N). Mirrors dp_eval.run_single_rollout but drives the
# BestOfNSteering policy and logs every replan.
# ---------------------------------------------------------------------------
def run_single_rollout_bon(
    bon: BestOfNSteering,
    env: FR3EvalEnv,
    initial_obs: dict,
    max_steps: int,
    key_listener: KeyListener,
    recorder: Optional[VideoRecorder],
    prompt: str,
    visualize: bool,
    episode_id: int,
    replan_logger: Optional[ReplanLogger] = None,
    saver: Optional[RolloutSaver] = None,
) -> str:
    """Run one Best-of-N rollout. Returns 'done' or 'aborted'.

    The caller resets the env and calls ``bon.reset()`` before this function.
    """
    obs = initial_obs
    key_listener.reset()
    if saver is not None:
        saver.begin_rollout()
    num_actions = 0
    num_replans = 0

    for step in range(max_steps):
        if key_listener.stop_requested:
            print(f"\n[rollout] 'q' at step {step} — stopping after "
                  f"{num_actions} action(s).")
            return "aborted"

        if recorder is not None:
            recorder.set_step(step)
        if visualize:
            show_policy_input(obs, step, prompt)

        queue_was_empty = len(bon.action_deque) == 0

        t0 = time.time()
        try:
            action = bon(obs)  # raw denormalized 8-dim action
        except Exception as e:
            print(f"[rollout] best-of-N raised after {num_actions} "
                  f"action(s): {e} — aborting.")
            return "aborted"
        num_actions += 1
        call_ms = (time.time() - t0) * 1000.0

        # A replan happened iff the queue was empty at the start of this call.
        if queue_was_empty:
            num_replans += 1
            if replan_logger is not None and bon.last_replan_info is not None:
                replan_logger.log(
                    episode_id=episode_id,
                    target_mode=bon.label_names[bon.target_mode],
                    N=bon.num_candidates,
                    info=bon.last_replan_info,
                )

        print(
            f"[step {step:4d}/{max_steps}] call={call_ms:6.1f} ms | "
            f"actions={num_actions} | replans={num_replans} | "
            f"queue={len(bon.action_deque)}"
        )

        # Record the step (obs + about-to-execute raw action) BEFORE execution.
        if saver is not None:
            try:
                saver.record_step(obs, np.asarray(action, dtype=np.float32))
            except Exception as e:
                print(f"[saver] record_step failed at step {step}: {e}")

        try:
            obs = env.step(action)
        except RuntimeError as e:
            print(f"[rollout] robot error at step {step}: {e}")
            print("[rollout] attempting automatic_error_recovery() ...")
            try:
                env.robot.automatic_error_recovery()
                print("[rollout] recovery ok — re-querying policy.")
                obs = env.get_observation()
            except Exception as e2:
                print(f"[rollout] recovery failed: {e2} — aborting.")
                return "aborted"

    print(f"[rollout] reached max_steps={max_steps} — done after "
          f"{num_actions} action(s), {num_replans} replan(s).")
    return "done"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model + Best-of-N assets
    p.add_argument("--agent", type=str, required=True,
                   help="path to the foundation robomimic .pth checkpoint "
                        "(e.g. bottle_dp/foundation_3mode_ep96.pth)")
    p.add_argument("--classifier", type=str, required=True,
                   help="path to the 3-way mode classifier "
                        "(mc_classifier_3way_best.pth)")
    p.add_argument("--target-mode", type=str, default="right",
                   help="target mode to steer toward: name (left/middle/right) "
                        "or class id (0/1/2). Default: right.")
    p.add_argument("--num-candidates", "-N", type=int, default=8,
                   help="number of candidate trajectories sampled per replan "
                        "(primary=8; supports 1 and 4). Default: 8.")
    p.add_argument("--expected-episode-actions", type=int, default=90,
                   help="fixed episode-length estimate used as the denominator "
                        "for the classifier's progress feature. Keep fixed "
                        "across methods and target modes. Default: 90.")
    p.add_argument("--seed", type=int, default=None,
                   help="optional seed for numpy/torch")

    # Robot (forwarded to FR3RobotEnv)
    p.add_argument("--zmq-host", default="localhost",
                   help="ZMQ host for the robot server")
    p.add_argument("--zmq-port", type=int, default=5555,
                   help="ZMQ port for the robot server")
    p.add_argument("--step-duration", type=float, default=0.3,
                   help="duration/speed_factor for each joint move (default: 0.3)")
    p.add_argument("--use-impedance", action="store_true",
                   help="use torque-based Cartesian impedance control")

    # Rollout loop
    p.add_argument("--max-steps", type=int, default=400,
                   help="max control steps per rollout")
    p.add_argument("--auto-continue", action="store_true",
                   help="don't prompt between rollouts, just keep going")
    p.add_argument("--prompt", default="",
                   help="(metadata only) label for video overlays / filenames")

    # Logging / recording / visualisation
    p.add_argument("--log-dir", default=None,
                   help="if set, write per-replan CSV + run metadata JSON here")
    p.add_argument("--save-data-dir", default=None,
                   help="if set, save rollout inputs into one robomimic HDF5 "
                        "per session (same schema as dp_eval)")
    p.add_argument("--save-data-default-mode", default=None,
                   choices=["left", "middle", "right"],
                   help="default mode tag for --save-data-dir under "
                        "--auto-continue")
    p.add_argument("--save-dir", default=None,
                   help="if set, write one MP4 per rollout to this directory")
    p.add_argument("--record-fps", type=float, default=5.0,
                   help="recording frame rate in Hz (default: 5)")
    p.add_argument("--visualize", action="store_true",
                   help="show an OpenCV window with the frames fed to the policy")

    return p


def resolve_target_mode(arg: str) -> int:
    a = str(arg).strip().lower()
    if a in MODE_NAME_TO_ID:
        return MODE_NAME_TO_ID[a]
    try:
        idx = int(a)
    except ValueError:
        raise ValueError(
            f"--target-mode must be one of {list(MODE_NAME_TO_ID)} or 0/1/2, "
            f"got {arg!r}"
        )
    if idx not in (0, 1, 2):
        raise ValueError(f"--target-mode id must be 0/1/2, got {idx}")
    return idx


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = build_parser().parse_args()
    target_mode = resolve_target_mode(args.target_mode)

    # 1. Load policy + read shape_meta / horizon
    policy, ckpt_dict, config = load_policy(args.agent, seed=args.seed)
    shape_meta = ckpt_dict.get("shape_metadata")
    if shape_meta is None:
        raise RuntimeError(
            f"checkpoint {args.agent} has no 'shape_metadata' — required for "
            f"local inference."
        )
    if "action_normalization_stats" not in ckpt_dict:
        raise RuntimeError(
            f"checkpoint {args.agent} has no 'action_normalization_stats' — "
            f"needed to denormalize candidate actions for the classifier and "
            f"the robot."
        )

    print("\n[policy] expected obs:")
    for k, shape in shape_meta["all_shapes"].items():
        print(f"   {k:30s} {tuple(shape)}")
    print(f"[policy] observation_horizon = "
          f"{config['algo']['horizon']['observation_horizon']}")
    print(f"[policy] action_horizon      = "
          f"{config['algo']['horizon']['action_horizon']}")
    print(f"[policy] prediction_horizon  = "
          f"{config['algo']['horizon']['prediction_horizon']}")

    # 2. Load the 3-way mode classifier.
    algo = policy.policy
    device = str(getattr(algo, "device", "cuda"))
    classifier, clf_checkpoint = load_mode_classifier(args.classifier, device)
    print(
        f"[classifier] {clf_checkpoint['n_classes']}-way loaded "
        f"(val_acc={clf_checkpoint.get('val_acc', float('nan')):.4f}, "
        f"state_dim={clf_checkpoint['state_dim']}, "
        f"action_dim_flat={clf_checkpoint['action_dim_flat']})"
    )

    # 3. Fixed-asset SHA-256 + run metadata (logged once per run).
    agent_sha = sha256_of_file(args.agent)
    clf_sha = sha256_of_file(args.classifier)
    print(f"[assets] agent      {agent_sha}")
    print(f"[assets] classifier {clf_sha}")
    run_meta = {
        "method": f"Same-classifier Best-of-{args.num_candidates}",
        "agent_path": os.path.abspath(args.agent),
        "agent_sha256": agent_sha,
        "classifier_path": os.path.abspath(args.classifier),
        "classifier_sha256": clf_sha,
        "target_mode": MODE_NAMES[target_mode],
        "target_mode_id": target_mode,
        "num_candidates": args.num_candidates,
        "expected_episode_actions": args.expected_episode_actions,
        "classifier_val_acc": float(clf_checkpoint.get("val_acc", float("nan"))),
        "timestamp": datetime.now().isoformat(),
    }

    # 4. Best-of-N steering policy.
    bon = BestOfNSteering(
        rollout_policy=policy,
        classifier=classifier,
        clf_checkpoint=clf_checkpoint,
        ckpt_dict=ckpt_dict,
        target_mode=target_mode,
        num_candidates=args.num_candidates,
        expected_episode_actions=args.expected_episode_actions,
        device=device,
    )
    print(
        f"\n[bon] Same-classifier Best-of-{args.num_candidates} | "
        f"target_mode={MODE_NAMES[target_mode]} (id={target_mode}) | "
        f"expected_episode_actions={args.expected_episode_actions}"
    )

    # 5. Build the env (starts the cameras it needs).
    print(f"\n[env] initializing FR3EvalEnv "
          f"(ZMQ {args.zmq_host}:{args.zmq_port}) ...")
    env = FR3EvalEnv(
        ckpt_dict=ckpt_dict,
        config=config,
        zmq_host=args.zmq_host,
        zmq_port=args.zmq_port,
        step_duration=args.step_duration,
        use_impedance=args.use_impedance,
    )

    # 6. Shared camera producer.
    producer = FrameProducer(
        env.realsense_pipeline, env.realsense_align,
        env.oak_pipeline, getattr(env, "oak_output", None),
    )
    if env.realsense_pipeline is not None or env.oak_pipeline is not None:
        producer.start()
        env.attach_producer(producer)
    else:
        print("[env] no RGB cameras needed by this checkpoint")

    # 7. Optional loggers/savers.
    replan_logger = ReplanLogger(args.log_dir, run_meta) if args.log_dir else None
    saver = RolloutSaver(save_dir=args.save_data_dir) if args.save_data_dir else None

    # 8. Rollout numbering — pick up where save_dir left off.
    rollout_idx = 0
    if args.save_dir and os.path.isdir(args.save_dir):
        existing = []
        for f in os.listdir(args.save_dir):
            m = re.match(r"rollout_(\d+)_", f)
            if m:
                existing.append(int(m.group(1)))
        if existing:
            rollout_idx = max(existing) + 1
            print(f"[init] resuming numbering at rollout_idx={rollout_idx}")

    # 9. Multi-rollout loop.
    rollout_stats = {"success": 0, "total": 0}
    try:
        with KeyListener() as key_listener:
            print("\n>>> 'q' during a rollout = stop early; Ctrl-C = quit. <<<\n")
            while True:
                print(f"\n=== Rollout {rollout_idx} "
                      f"(target={MODE_NAMES[target_mode]}, N={args.num_candidates}) ===")

                # Reset policy + robot BEFORE opening the recorder. Clearing the
                # action deque and previous-state buffer happens in bon.reset().
                policy.start_episode()
                bon.reset()
                initial_obs = env.reset()

                recorder = None
                if args.save_dir:
                    recorder = VideoRecorder(
                        save_dir=args.save_dir,
                        rollout_idx=rollout_idx,
                        producer=producer,
                        fps=args.record_fps,
                        prompt=args.prompt or MODE_NAMES[target_mode],
                    )
                    recorder.start()

                try:
                    status = run_single_rollout_bon(
                        bon=bon,
                        env=env,
                        initial_obs=initial_obs,
                        max_steps=args.max_steps,
                        key_listener=key_listener,
                        recorder=recorder,
                        prompt=args.prompt or MODE_NAMES[target_mode],
                        visualize=args.visualize,
                        episode_id=rollout_idx,
                        replan_logger=replan_logger,
                        saver=saver,
                    )
                finally:
                    if recorder is not None:
                        recorder.close()

                rollout_idx += 1
                print(f"[rollout] finished status={status!r}")

                # Open gripper between rollouts.
                try:
                    env.robot.open_gripper()
                except Exception as e:
                    print(f"[warn] open_gripper failed ({e}), reconnecting...")
                    try:
                        env.robot.reconnect()
                        env.robot.open_gripper()
                    except Exception as e2:
                        print(f"[warn] open_gripper still failed: {e2}")

                if args.auto_continue:
                    rollout_stats["total"] += 1
                    if saver is not None and saver.has_frames():
                        default_mode = args.save_data_default_mode or "left"
                        if args.save_data_default_mode is None:
                            print(f"[saver] --auto-continue without "
                                  f"--save-data-default-mode; defaulting to "
                                  f"{default_mode!r}.")
                        saver.end_rollout(
                            mode=default_mode,
                            source_file=f"bon_rollout_{rollout_idx - 1}",
                        )
                    continue

                # Interactive labeling. Physical mode / success are from the
                # actual robot outcome, NOT the classifier prediction.
                success = False
                if args.save_dir or saver is not None:
                    if saver is not None:
                        while True:
                            mode = prompt_line(
                                "\nWhich mode did the robot ACTUALLY do? "
                                "[left/middle/right] ",
                                key_listener,
                            )
                            if mode in RolloutSaver.VALID_MODES:
                                break
                            print(f"  invalid mode {mode!r}; must be one of "
                                  f"{RolloutSaver.VALID_MODES}.")
                    else:
                        mode = prompt_line(
                            "\nWhich mode did the robot ACTUALLY do? ",
                            key_listener,
                        )
                    mode_tag = "".join(
                        c if c.isalnum() else "_" for c in mode
                    ).strip("_") or "unspecified"

                    success_ans = prompt_line(
                        "\nWas this rollout successful? [y/N]: ", key_listener
                    )
                    success = success_ans in ("y", "yes")
                    print(f"[rollout] actual_mode={mode_tag!r} | "
                          f"{'SUCCESS' if success else 'FAILURE'}")

                    if saver is not None and saver.has_frames():
                        saver.end_rollout(
                            mode=mode,
                            source_file=f"bon_rollout_{rollout_idx - 1}"
                            + ("_success" if success else "_failure"),
                        )

                    if recorder is not None and os.path.exists(recorder.path):
                        base, ext = os.path.splitext(recorder.path)
                        new_path = (
                            f"{base}_target-{MODE_NAMES[target_mode]}"
                            f"_actual-{mode_tag}_"
                            f"{'success' if success else 'failure'}{ext}"
                        )
                        try:
                            os.rename(recorder.path, new_path)
                            print(f"[rollout] renamed video -> {new_path}")
                        except OSError as e:
                            print(f"[rollout] rename failed: {e}")
                else:
                    success_ans = prompt_line(
                        "\nWas this rollout successful? [y/N]: ", key_listener
                    )
                    success = success_ans in ("y", "yes")

                rollout_stats["total"] += 1
                if success:
                    rollout_stats["success"] += 1
                if rollout_stats["total"] > 0:
                    sr = rollout_stats["success"] / rollout_stats["total"] * 100
                    print(f"[stats] success rate: "
                          f"{rollout_stats['success']}/{rollout_stats['total']} "
                          f"({sr:.1f}%)")

                ans = prompt_line(
                    "\nRun another rollout? [Y/n/prompt=<new prompt>]: ",
                    key_listener,
                )
                if ans in ("n", "no", "q", "quit", "exit"):
                    print("Exiting.")
                    break
                if ans.startswith("prompt="):
                    args.prompt = ans[len("prompt="):].strip() or args.prompt
                    print(f"[rollout] new prompt: {args.prompt!r}")

    except KeyboardInterrupt:
        print("\nCtrl-C — exiting.")
    finally:
        if saver is not None:
            try:
                saver.finalize_h5()
            except Exception as e:
                print(f"[saver] finalize_h5 failed: {e}")
        if replan_logger is not None:
            replan_logger.close()
        producer.stop()
        if env.oak_pipeline is not None:
            try:
                env.oak_pipeline.stop()
            except Exception:
                pass
        if env.realsense_pipeline is not None:
            try:
                env.realsense_pipeline.stop()
            except Exception:
                pass
        if args.visualize:
            cv2.destroyAllWindows()

        if rollout_stats["total"] > 0:
            sr = rollout_stats["success"] / rollout_stats["total"] * 100
            print("\n" + "=" * 50)
            print(f"Completed {rollout_stats['total']} rollout(s) | "
                  f"success rate {rollout_stats['success']}/"
                  f"{rollout_stats['total']} ({sr:.1f}%)")
            print("=" * 50)


if __name__ == "__main__":
    main()
