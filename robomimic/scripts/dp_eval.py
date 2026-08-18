"""
dp_eval.py — Multi-rollout evaluation of a *local* robomimic diffusion-policy
checkpoint on the real Franka FR3.

Local-model analogue of
``/home/jiuzl/robot_camera_control/pi05_robot_control/evaluation.py``.

Robot control + observation building is delegated to ``FR3RobotEnv`` from
``/home/jiuzl/robot_camera_control/frankar3_control/franka_r3_env.py`` (the same
class used by ``run_policy_real_robot.py``). We subclass it only to add
``robot0_gripper_qpos`` support (the bottle_dp checkpoint expects it) and to
read camera frames from a shared :class:`FrameProducer` so inference and video
recording don't both poll the cameras directly.

Features (parity with evaluation.py):
  * --max-steps caps each rollout
  * Multi-rollout loop with per-rollout success/mode prompts
  * 'q' during a rollout = stop early; Ctrl-C = exit program
  * --save-dir writes a side-by-side base+wrist MP4 per rollout at --record-fps
  * --visualize shows the exact frames being fed to the policy

Example::

    python dp_eval.py \\
        --agent /home/jiuzl/robomimic_suite/robomimic/ckpts/last_ep36.pth \\
        --zmq-host localhost --zmq-port 5555 \\
        --max-steps 400 --save-dir ./eval_videos --visualize
"""

import argparse
import json
import math
import os
import re
import select
import sys
import termios
import threading
import time
import tty
from datetime import datetime
from typing import Optional

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils

# All robot + camera code lives in robot_camera_control, which now sits next to
# the robomimic repo at <robomimic_suite>/robot_camera_control. Prepend that
# path to sys.path so we use this copy rather than whatever an old `pip install
# -e` may still resolve to (e.g. the renamed robot_camera_control_recorder).
_RCC_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "..", "..", "robot_camera_control")
)
if os.path.isdir(_RCC_DIR) and _RCC_DIR not in sys.path:
    sys.path.insert(0, _RCC_DIR)

from frankar3_control.franka_r3_env import FR3RobotEnv  # noqa: E402
from ur5e_control.realsense_camera_utils import (  # noqa: E402
    get_latest_images_from_realsense,
)
from ur5e_control.oak_camera_utils import get_image_from_oak_camera  # noqa: E402


# Action interpretation constants (match pi05_fr3_control.py / evaluation.py)
GRIPPER_CLOSE_THRESHOLD = 0.04            # metres — below => close, above => open
MAX_DELTA_JOINT_POSITION = np.deg2rad(5.0)  # per-joint clamp between consecutive actions


# ---------------------------------------------------------------------------
# Optional inference-time mode classifier (see
# ckpts/INFERENCE_CLASSIFIER_LOGGING.md). Logs softmax over L/(M)/R given the
# DP-predicted action chunk + current joint/gripper state + progress fraction.
# ---------------------------------------------------------------------------
class SinusoidalEmbedding(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.dim = d

    def forward(self, p):
        h = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(h, device=p.device) / h)
        a = p.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class MultiClassClf(nn.Module):
    """3-way (L/M/R) or 2-way (L/R) classifier on (state, action_chunk, progress)."""

    def __init__(self, sd, ad, pd, hd, n_classes, dr):
        super().__init__()
        self.progress_emb = SinusoidalEmbedding(pd)
        self.bb = nn.Sequential(
            nn.Linear(sd + ad + pd, hd), nn.LayerNorm(hd), nn.ReLU(),
            nn.Linear(hd, hd // 2), nn.LayerNorm(hd // 2), nn.ReLU(),
        )
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(hd // 2, n_classes)

    def forward(self, s, a, p):
        return self.head(self.drop(self.bb(torch.cat([s, a, self.progress_emb(p)], dim=-1))))


class ModeLogger:
    """Real-time mode probability scorer for DP rollout."""

    def __init__(self, classifier_ckpt_path: str, ckpt_dict: dict, device: str = "cuda"):
        self.device = device
        ck = torch.load(classifier_ckpt_path, map_location=device, weights_only=False)
        self.clf = MultiClassClf(
            ck["state_dim"], ck["action_dim_flat"], ck["progress_emb_dim"],
            ck["hidden_dim"], ck["n_classes"], ck["dropout"],
        ).to(device).eval()
        self.clf.load_state_dict(ck["model_state_dict"])
        self.n_classes = ck["n_classes"]
        self.val_acc = ck["val_acc"]
        self.action_dim_flat = ck["action_dim_flat"]
        self.label_names = ["L", "M", "R"] if self.n_classes == 3 else ["L", "R"]
        print(
            f"[ModeLogger] {self.n_classes}-way classifier loaded "
            f"(val_acc={self.val_acc:.3f}, expects action_dim_flat={self.action_dim_flat})"
        )

        # Denormalization stats (from DP ckpt) — action chunk is fed in [-1,1]
        # space and the classifier was trained on raw joint angles (rad), so
        # we have to scale+offset before passing it in.
        ans = ckpt_dict["action_normalization_stats"]["actions"]
        self.scale = torch.from_numpy(np.array(ans["scale"]).reshape(1, -1)).float().to(device)
        self.offset = torch.from_numpy(np.array(ans["offset"]).reshape(1, -1)).float().to(device)

        # 2-frame state stack maintained across calls; reset() between rollouts.
        self.prev_state = None

    def reset(self):
        self.prev_state = None

    def log(self, action_chunk_norm, obs: dict, step_count: int, est_total_steps: int = 80):
        """
        Args:
            action_chunk_norm: torch tensor (Ta, Da) — DP output in normalized [-1, 1] space.
            obs: dict with torch tensors for
                "robot0_joint_pos"     shape (7,) or (To, 7)
                "robot0_gripper_qpos"  shape (1,) or (To, 1)
                The classifier was trained on two CONSECUTIVE control-step states
                [s_(t-1), s_t]. If a 2-frame stack is passed (the env stacks the
                To most-recent consecutive frames), its last two frames are used
                directly. Only if a single frame is passed do we fall back to the
                cached previous-call state — which, because log() runs once per
                replan, would otherwise be the state from ~action_horizon steps
                ago (t-8), not t-1.
            step_count: current execution step.
            est_total_steps: typical demo length, used for progress fraction.
        Returns:
            probs: numpy array of softmax probabilities.
        """
        action_chunk_denorm = action_chunk_norm.to(self.device) * self.scale + self.offset
        action_flat = action_chunk_denorm.reshape(1, -1).float()
        if action_flat.shape[1] != self.action_dim_flat:
            print(
                f"[ModeLogger] WARNING: chunk produces flat dim {action_flat.shape[1]} "
                f"but classifier expects {self.action_dim_flat} — skipping log."
            )
            return None

        joint = obs["robot0_joint_pos"].to(self.device).float().reshape(-1, 7)
        gripper = obs["robot0_gripper_qpos"].to(self.device).float().reshape(-1, 1)
        raw_states = torch.cat([joint, gripper], dim=-1)  # [T_available, 8]
        cur_state = raw_states[-1]
        if raw_states.shape[0] >= 2:
            # Consecutive control-step states [s_(t-1), s_t] from the env stack.
            state_window = raw_states[-2:].reshape(1, -1)
        else:
            if self.prev_state is None:
                self.prev_state = cur_state.clone()
            state_window = torch.cat([self.prev_state, cur_state], dim=-1).unsqueeze(0)
        self.prev_state = cur_state.clone()

        progress = torch.tensor(
            [min(step_count / max(est_total_steps, 1), 1.0)], device=self.device
        ).float()

        with torch.no_grad():
            logits = self.clf(state_window, action_flat, progress)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        argmax_name = self.label_names[int(probs.argmax())]
        prob_str = "  ".join([f"P({n})={p:.3f}" for n, p in zip(self.label_names, probs)])
        print(f"  [mode] step {step_count:3d}  prog={progress.item():.2f}  {prob_str}  -> {argmax_name}")
        return probs


# ---------------------------------------------------------------------------
# RolloutSaver — write rollout inputs to a robomimic-compatible HDF5 in the
# same schema as ckpts/example_realrobot_demo.h5. Each session creates ONE
# h5 file (timestamped); each rollout appends a `demo_<i>` group. The masks
# (left/middle/right + train/valid) are written once at the end via
# finalize_h5(). Schema:
#   data/
#     attrs: env_args (JSON), total (sum of num_samples)
#     demo_<i>/
#       attrs: mode (left|middle|right), num_samples, source_file
#       actions  (T, 8)   float32  — 7 joint targets + 1 gripper width
#       states   (T, 8)   float32  — 7 joint positions + 1 gripper qpos
#       dones    (T,)     int64    — zeros, last = 1
#       rewards  (T,)     float32  — zeros
#       obs/
#         agentview_image     (T, 224, 224, 3) uint8
#         oak_image           (T, 224, 224, 3) uint8
#         robot0_joint_pos    (T, 7)            float32
#         robot0_gripper_qpos (T, 1)            float32
#   mask/{left,middle,right,train,valid}
# ---------------------------------------------------------------------------
class RolloutSaver:
    """Append-mode HDF5 writer for real-robot rollouts."""

    VALID_MODES = ("left", "middle", "right")
    IMG_KEYS = ("agentview_image", "oak_image")
    LOWDIM_KEYS = ("robot0_joint_pos", "robot0_gripper_qpos")

    def __init__(self, save_dir: str, env_name: str = "real_obstacle_rollout"):
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_path = os.path.join(save_dir, f"realrobot_demo_{ts}.h5")
        self._env_name = env_name
        # Bootstrap the file so subsequent end_rollout() calls just append.
        with h5py.File(self.save_path, "w") as h:
            g = h.create_group("data")
            g.attrs["env_args"] = json.dumps(
                {"env_name": env_name, "type": 1, "env_kwargs": {}}
            )
            g.attrs["total"] = np.int64(0)
        # Per-rollout in-memory buffer; flushed on end_rollout().
        self._buf = None
        print(f"[saver] writing rollouts to {self.save_path}")

    def begin_rollout(self):
        self._buf = {
            "actions": [],
            "states": [],
            "agentview_image": [],
            "oak_image": [],
            "robot0_joint_pos": [],
            "robot0_gripper_qpos": [],
        }

    def has_frames(self) -> bool:
        return self._buf is not None and len(self._buf["actions"]) > 0

    @staticmethod
    def _latest_frame(arr: np.ndarray) -> np.ndarray:
        """Drop the To-stack axis the env adds (axis 0) if present."""
        a = np.asarray(arr)
        # Images come as (To, H, W, 3); low-dim as (To, D). Single-frame raw
        # passes through unchanged. Heuristic: peel one axis if it looks like
        # the stack axis (small leading dim).
        if a.ndim == 4 and a.shape[-1] == 3:
            return a[-1]
        if a.ndim == 2 and a.shape[0] <= 8 and a.shape[1] in (1, 7, 8):
            return a[-1]
        return a

    def record_step(self, obs: dict, action: np.ndarray):
        """Record one timestep BEFORE the action is executed."""
        if self._buf is None:
            return
        # --- images: keep HWC uint8 at 224x224 (env already resizes) ---
        for k in self.IMG_KEYS:
            if k not in obs:
                continue
            img = self._latest_frame(obs[k])
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
            # Defensive resize in case the env returned something other than 224.
            if img.shape[:2] != (224, 224):
                img = cv2.resize(img, (224, 224))
            self._buf[k].append(img.copy())

        # --- low-dim state ---
        jp = self._latest_frame(obs.get("robot0_joint_pos", np.zeros(7))).astype(np.float32)
        gq = self._latest_frame(obs.get("robot0_gripper_qpos", np.zeros(1))).astype(np.float32)
        if gq.ndim == 0:
            gq = gq.reshape(1)
        if gq.shape[-1] != 1:
            gq = gq.reshape(1)
        self._buf["robot0_joint_pos"].append(jp.copy())
        self._buf["robot0_gripper_qpos"].append(gq.copy())
        # state = [joint_pos (7), gripper_qpos (1)] — 8 dims.
        self._buf["states"].append(
            np.concatenate([jp.flatten(), gq.flatten()]).astype(np.float32)
        )
        # action — denormalized 8-dim from policy(ob=obs)
        a = np.asarray(action, dtype=np.float32).flatten()
        if a.shape[0] != 8:
            print(f"[saver] WARNING: action dim {a.shape[0]} != 8; padding/truncating.")
            tmp = np.zeros(8, dtype=np.float32)
            tmp[: min(8, a.shape[0])] = a[: min(8, a.shape[0])]
            a = tmp
        self._buf["actions"].append(a)

    def end_rollout(self, mode: str, source_file: str = "") -> Optional[str]:
        """Flush the buffered rollout to the h5 file as a new demo_<i> group."""
        if not self.has_frames():
            self._buf = None
            return None
        if mode not in self.VALID_MODES:
            print(
                f"[saver] WARNING: mode={mode!r} is not in {self.VALID_MODES}; "
                f"writing anyway — finalize_h5() will not include it in masks."
            )

        actions = np.stack(self._buf["actions"]).astype(np.float32)         # (T, 8)
        states = np.stack(self._buf["states"]).astype(np.float32)            # (T, 8)
        T = actions.shape[0]
        dones = np.zeros(T, dtype=np.int64)
        dones[-1] = 1
        rewards = np.zeros(T, dtype=np.float32)
        agent_imgs = np.stack(self._buf["agentview_image"]) if self._buf["agentview_image"] else None
        oak_imgs = np.stack(self._buf["oak_image"]) if self._buf["oak_image"] else None
        jp = np.stack(self._buf["robot0_joint_pos"]).astype(np.float32)
        gq = np.stack(self._buf["robot0_gripper_qpos"]).astype(np.float32)
        if gq.ndim == 1:
            gq = gq[:, None]

        with h5py.File(self.save_path, "a") as h:
            data = h["data"]
            existing = [k for k in data.keys() if k.startswith("demo_")]
            next_idx = max(
                (int(k.split("_")[1]) for k in existing if k.split("_")[1].isdigit()),
                default=-1,
            ) + 1
            demo_name = f"demo_{next_idx}"
            g = data.create_group(demo_name)
            g.create_dataset("actions", data=actions)
            g.create_dataset("states", data=states)
            g.create_dataset("dones", data=dones)
            g.create_dataset("rewards", data=rewards)
            obs_g = g.create_group("obs")
            if agent_imgs is not None:
                obs_g.create_dataset("agentview_image", data=agent_imgs)
            if oak_imgs is not None:
                obs_g.create_dataset("oak_image", data=oak_imgs)
            obs_g.create_dataset("robot0_joint_pos", data=jp)
            obs_g.create_dataset("robot0_gripper_qpos", data=gq)
            g.attrs["mode"] = mode
            g.attrs["num_samples"] = np.int64(T)
            g.attrs["source_file"] = source_file or f"dp_eval_{demo_name}"
            data.attrs["total"] = np.int64(int(data.attrs["total"]) + T)

        print(f"[saver] wrote {demo_name} ({T} steps, mode={mode!r}) -> {self.save_path}")
        self._buf = None
        return demo_name

    def finalize_h5(self, train_frac: float = 0.9, seed: int = 0):
        """Add mask/{left,middle,right,train,valid} groups. Idempotent."""
        rng = np.random.default_rng(seed)
        with h5py.File(self.save_path, "a") as h:
            if "data" not in h or not any(
                k.startswith("demo_") for k in h["data"].keys()
            ):
                print("[saver] finalize: no demos to mask; skipping.")
                return
            demos = sorted(
                (k for k in h["data"].keys() if k.startswith("demo_")),
                key=lambda x: int(x.split("_")[1]),
            )
            per_mode = {m: [] for m in self.VALID_MODES}
            for d in demos:
                m = h[f"data/{d}"].attrs.get("mode", "")
                if isinstance(m, bytes):
                    m = m.decode()
                if m in per_mode:
                    per_mode[m].append(d)
            if "mask" in h:
                del h["mask"]
            mask = h.create_group("mask")
            for mode_name, dlist in per_mode.items():
                mask.create_dataset(
                    mode_name, data=np.array([d.encode() for d in dlist])
                )
            train, valid = [], []
            for mode_name, dlist in per_mode.items():
                shuffled = list(dlist)
                rng.shuffle(shuffled)
                n_valid = max(1, int(len(shuffled) * (1 - train_frac))) if shuffled else 0
                valid += shuffled[:n_valid]
                train += shuffled[n_valid:]
            mask.create_dataset("train", data=np.array([d.encode() for d in train]))
            mask.create_dataset("valid", data=np.array([d.encode() for d in valid]))
        print(
            f"[saver] finalize: wrote masks "
            f"(left={len(per_mode['left'])}, middle={len(per_mode['middle'])}, "
            f"right={len(per_mode['right'])}, train={len(train)}, valid={len(valid)})"
        )


# ---------------------------------------------------------------------------
# FR3 env subclass: reuse FR3RobotEnv for everything; only add
#   1) robot0_gripper_qpos (returns the gripper width as a (1,) array)
#   2) camera reads via a shared FrameProducer to avoid double-polling
# ---------------------------------------------------------------------------
class FR3EvalEnv(FR3RobotEnv):
    """FR3RobotEnv variant for dp_eval.py.

    - Adds ``robot0_gripper_qpos`` to :meth:`get_low_dim_obs` (returns a 1-D
      array containing the current gripper width, matching how the training
      data was recorded — see ``franka_vr_control_recover_client.cpp`` and
      ``script/synchronize_data.py`` in ``robot_camera_control``).
    - When a :class:`FrameProducer` is attached via :meth:`attach_producer`,
      :meth:`get_image_obs` reads RGB frames from the producer cache instead of
      polling the camera pipelines directly. This lets the video recorder and
      inference share a single camera reader.
    - Overrides :meth:`step` to interpret the model's 8-dim action as
      ``[joint_targets (7), gripper_width (1)]`` and drive the robot via
      ``move_to_joints``, with the same 5° per-joint safety clamp used in
      ``pi05_robot_control/evaluation.py``. The parent class's interpretation
      (rel pos + rel rot-vec + gripper sign) does not match how this model
      was trained — using it caused libfranka Cartesian reflex aborts.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._producer: Optional["FrameProducer"] = None
        # Re-derive gripper open/closed from the robot, since our step()
        # interpretation of the gripper bit differs from the parent's.
        try:
            self._gripper_open = self.robot.is_gripper_open()
        except Exception:
            self._gripper_open = True

    def attach_producer(self, producer: "FrameProducer"):
        self._producer = producer

    # -- new obs key ----------------------------------------------------------
    def get_low_dim_obs(self, key):
        if "gripper_qpos" in key:
            return np.array(
                [float(self.robot.get_gripper_width())], dtype=np.float32
            )
        return super().get_low_dim_obs(key)

    # -- camera reads via producer (only RGB; depth/pointcloud fall through) --
    def get_image_obs(self, key):
        if self._producer is not None:
            if "agentview_image" in key:
                raw = self._producer.get_latest_base()
                if raw is None:
                    raise RuntimeError("base camera frame not ready")
                h, w = self.obs_shapes[key][1], self.obs_shapes[key][2]
                return cv2.resize(raw, (w, h))
            if "oak_image" in key:
                raw = self._producer.get_latest_wrist()
                if raw is None:
                    raise RuntimeError("wrist camera frame not ready")
                h, w = self.obs_shapes[key][1], self.obs_shapes[key][2]
                return cv2.resize(raw, (w, h))
        return super().get_image_obs(key)

    # -- joint-position action execution --------------------------------------
    def step(self, action):
        """Execute one 8-dim action [joint_targets (7), gripper_width (1)].

        The first 7 entries are absolute target joint positions (radians);
        the 8th is a gripper-width target (metres). We clamp each joint's
        delta to ``MAX_DELTA_JOINT_POSITION`` and command the robot via
        ``move_to_joints``. Gripper open/close is hysteretic against
        ``GRIPPER_CLOSE_THRESHOLD`` with local-state debouncing.
        """
        action = np.asarray(action, dtype=float).flatten()
        if action.shape[0] < 8:
            raise ValueError(
                f"FR3EvalEnv.step expects an 8-dim action "
                f"[joint_targets(7), gripper_width(1)] but got shape {action.shape}"
            )

        target_joints = action[:7].copy()
        gripper_target = float(action[7])

        # Per-joint delta clamp (safety) — matches evaluation.py.
        current_joints = np.asarray(
            self.robot.get_joint_positions(), dtype=float
        )
        delta = target_joints - current_joints
        max_abs = float(np.max(np.abs(delta)))
        if max_abs > MAX_DELTA_JOINT_POSITION:
            target_joints = current_joints + np.clip(
                delta, -MAX_DELTA_JOINT_POSITION, MAX_DELTA_JOINT_POSITION
            )
            print(f"[step] joint delta clamped (max={np.rad2deg(max_abs):.1f}° "
                  f"-> {np.rad2deg(MAX_DELTA_JOINT_POSITION):.1f}°)")

        # ``step_duration`` is passed straight through as ``move_to_joints``
        # speed_factor (lower = slower). evaluation.py uses 0.25 by default.
        self.robot.move_to_joints(target_joints, speed_factor=self.step_duration)

        want_open = gripper_target > GRIPPER_CLOSE_THRESHOLD
        if want_open and not self._gripper_open:
            self.robot.open_gripper()
            self._gripper_open = True
        elif not want_open and self._gripper_open:
            self.robot.close_gripper()
            self._gripper_open = False

        return self.get_observation()


# ---------------------------------------------------------------------------
# Non-blocking 'q' keypress listener
# ---------------------------------------------------------------------------
class KeyListener:
    """Watch stdin in cbreak mode; set ``stop_requested`` when 'q' is pressed.

    Ctrl-C still raises KeyboardInterrupt because cbreak leaves ISIG enabled.
    """

    def __init__(self):
        self.stop_requested = False
        self._running = False
        self._thread = None
        self._fd = sys.stdin.fileno()
        self._old_settings = None

    def __enter__(self):
        if sys.stdin.isatty():
            self._old_settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            self._running = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._old_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)

    def reset(self):
        self.stop_requested = False

    def suspend(self) -> bool:
        if not self._running:
            return False
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        return True

    def resume(self):
        if self._running or self._old_settings is None:
            return
        self.stop_requested = False
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            try:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
            except (OSError, ValueError):
                return
            if rlist:
                ch = sys.stdin.read(1)
                if ch and ch.lower() == "q":
                    self.stop_requested = True


def prompt_line(msg: str, key_listener: KeyListener) -> str:
    was_running = key_listener.suspend()
    try:
        if key_listener._old_settings is not None:
            termios.tcsetattr(
                key_listener._fd, termios.TCSADRAIN, key_listener._old_settings
            )
        try:
            return input(msg).strip().lower()
        finally:
            if key_listener._old_settings is not None:
                tty.setcbreak(key_listener._fd)
    finally:
        if was_running:
            key_listener.resume()


# ---------------------------------------------------------------------------
# Background camera reader. Owns the only thread that polls each camera
# pipeline; both inference (via FR3EvalEnv) and the video recorder read from
# its frame cache.
# ---------------------------------------------------------------------------
class FrameProducer:
    def __init__(self, rs_pipeline, rs_align, oak_pipeline, oak_output):
        self._rs = (rs_pipeline, rs_align) if rs_pipeline is not None else None
        self._oak = (oak_pipeline, oak_output) if oak_pipeline is not None else None
        self._base_lock = threading.Lock()
        self._wrist_lock = threading.Lock()
        self._latest_base = None
        self._latest_wrist = None
        self._running = False
        self._threads = []

    def start(self, first_frame_timeout: float = 5.0):
        self._running = True
        if self._rs is not None:
            t = threading.Thread(target=self._run_base, daemon=True)
            t.start()
            self._threads.append(t)
        if self._oak is not None:
            t = threading.Thread(target=self._run_wrist, daemon=True)
            t.start()
            self._threads.append(t)

        t0 = time.time()
        while time.time() - t0 < first_frame_timeout:
            ok_base = (self._rs is None) or (self._latest_base is not None)
            ok_wrist = (self._oak is None) or (self._latest_wrist is not None)
            if ok_base and ok_wrist:
                return
            time.sleep(0.05)
        raise TimeoutError("FrameProducer: cameras did not produce frames in time")

    def stop(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=2.0)

    def _run_base(self):
        rs_pipeline, rs_align = self._rs
        while self._running:
            try:
                bgr, _, _ = get_latest_images_from_realsense(
                    rs_pipeline, require_depth=False, align=rs_align
                )
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except Exception as e:
                print(f"[producer] base camera error: {e}")
                time.sleep(0.05)
                continue
            with self._base_lock:
                self._latest_base = rgb

    def _run_wrist(self):
        oak_pipeline, oak_output = self._oak
        while self._running:
            try:
                bgr, _ = get_image_from_oak_camera(oak_pipeline, oak_output)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except Exception as e:
                print(f"[producer] wrist camera error: {e}")
                time.sleep(0.05)
                continue
            with self._wrist_lock:
                self._latest_wrist = rgb

    def get_latest_base(self):
        with self._base_lock:
            return None if self._latest_base is None else self._latest_base.copy()

    def get_latest_wrist(self):
        with self._wrist_lock:
            return None if self._latest_wrist is None else self._latest_wrist.copy()


# ---------------------------------------------------------------------------
# Side-by-side base|wrist MP4 recorder (samples FrameProducer at fixed fps)
# ---------------------------------------------------------------------------
class VideoRecorder:
    def __init__(self, save_dir: str, rollout_idx: int, producer: FrameProducer,
                 fps: float, prompt: str = ""):
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(save_dir, f"rollout_{rollout_idx:03d}_{ts}.mp4")
        self.producer = producer
        self.fps = float(fps)
        self._period = 1.0 / self.fps
        self.prompt = prompt
        self._running = False
        self._thread = None
        self._writer = None
        self._frame_count = 0
        self._step = 0

    def set_step(self, step: int):
        self._step = step

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def close(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._frame_count > 0:
            print(f"[recorder] wrote {self.path} "
                  f"({self._frame_count} frames @ {self.fps} fps)")
        else:
            print(f"[recorder] no frames captured — {self.path} not created")

    def _open_writer(self, base: np.ndarray, wrist: np.ndarray):
        if wrist.shape[:2] != base.shape[:2]:
            wrist = cv2.resize(wrist, (base.shape[1], base.shape[0]))
        h = base.shape[0]
        w = base.shape[1] + wrist.shape[1]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(self.path, fourcc, self.fps, (w, h))
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {self.path}")

    def _write_frame(self, base: np.ndarray, wrist: np.ndarray):
        if wrist.shape[:2] != base.shape[:2]:
            wrist = cv2.resize(wrist, (base.shape[1], base.shape[0]))
        frame_rgb = np.concatenate([base, wrist], axis=1)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(frame_bgr, f"step {self._step}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        if self.prompt:
            cv2.putText(frame_bgr, f"prompt: {self.prompt}",
                        (5, frame_bgr.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        self._writer.write(frame_bgr)
        self._frame_count += 1

    def _run(self):
        next_t = time.time()
        while self._running:
            now = time.time()
            if now < next_t:
                time.sleep(min(0.01, next_t - now))
                continue
            base = self.producer.get_latest_base()
            wrist = self.producer.get_latest_wrist()
            if base is not None and wrist is not None:
                if self._writer is None:
                    self._open_writer(base, wrist)
                self._write_frame(base, wrist)
            next_t += self._period
            if next_t < now:
                next_t = now + self._period


# ---------------------------------------------------------------------------
# Visualisation of policy input
# ---------------------------------------------------------------------------
VIS_WINDOW = "policy input (agentview | oak)"


def show_policy_input(obs: dict, step: int, prompt: str):
    panels = []
    for key in ("agentview_image", "oak_image"):
        if key in obs:
            img = obs[key]
            if img.ndim == 4:  # (To, H, W, C) -> latest
                img = img[-1]
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
            panels.append(img)
    if not panels:
        return
    h = max(p.shape[0] for p in panels)
    panels = [cv2.resize(p, (p.shape[1] * h // p.shape[0], h)) for p in panels]
    frame_rgb = np.concatenate(panels, axis=1)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(frame_bgr, f"step {step}", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    if prompt:
        cv2.putText(frame_bgr, f"prompt: {prompt}",
                    (5, frame_bgr.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imshow(VIS_WINDOW, frame_bgr)
    cv2.waitKey(1)


# ---------------------------------------------------------------------------
# Rollout loop
# ---------------------------------------------------------------------------
def run_single_rollout(
    policy,
    env: FR3EvalEnv,
    initial_obs: dict,
    max_steps: int,
    key_listener: KeyListener,
    recorder: Optional[VideoRecorder],
    prompt: str,
    visualize: bool,
    exec_horizon: Optional[int] = None,
    mode_logger: Optional["ModeLogger"] = None,
    est_total_steps: int = 80,
    debug_n_infer: int = 1,
    saver: Optional["RolloutSaver"] = None,
) -> str:
    """Run one rollout. Returns 'done' (max_steps reached) or 'aborted'.

    ``initial_obs`` must be the observation returned by ``env.reset()``; the
    caller is responsible for resetting the env (and calling
    ``policy.start_episode()``) before invoking this function. That separation
    lets the caller start the video recorder *after* the robot has returned to
    home so the return-to-home motion isn't captured in the MP4.

    If ``exec_horizon`` is set, only the first ``exec_horizon`` actions of each
    freshly-inferred chunk are executed; remaining queued actions are flushed
    and the next call re-infers. Defaults to the checkpoint's action_horizon.
    """
    obs = initial_obs
    key_listener.reset()
    if mode_logger is not None:
        mode_logger.reset()
    if saver is not None:
        saver.begin_rollout()
    num_actions_inferred = 0
    num_reinfers = 0
    chunk_step = 0  # index within the current inferred chunk (1-based)

    # Underlying DiffusionPolicy keeps an action_queue we can flush to trigger
    # re-inference. Other algos may not have one — gate everything on this.
    inner = getattr(policy, "policy", None)
    action_queue = getattr(inner, "action_queue", None) if inner is not None else None
    can_truncate = action_queue is not None and exec_horizon is not None
    debug_active = (
        debug_n_infer > 1 and inner is not None and action_queue is not None
    )
    if debug_active:
        print(
            f"\n[debug] Diagnostic mode ON: every re-inference will run "
            f"{debug_n_infer} inferences; only inference #1 will be executed."
        )

    for step in range(max_steps):
        if key_listener.stop_requested:
            print(
                f"\n[rollout] 'q' at step {step} — stopping after "
                f"{num_actions_inferred} inferred action(s)."
            )
            return "aborted"

        if recorder is not None:
            recorder.set_step(step)
        if visualize:
            show_policy_input(obs, step, prompt)

        # Diagnostic: whenever a fresh inference WOULD happen (queue empty),
        # instead run N inferences on the same obs, print each classifier
        # result, and prefill the queue with chunk #1 so the policy() call
        # below just pops without inferring again.
        did_diagnostic = False
        if debug_active and len(action_queue) == 0:
            ob_prepared = policy._prepare_observation(obs)

            clf_obs = None
            try:
                # Keep the full To-frame stack so ModeLogger.log can use the two
                # consecutive control-step frames [s_(t-1), s_t] directly.
                jp = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)
                gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                clf_obs = {
                    "robot0_joint_pos": torch.from_numpy(jp),
                    "robot0_gripper_qpos": torch.from_numpy(gq),
                }
            except KeyError as e:
                print(f"[debug] obs missing {e}; classifier scoring will be skipped.")

            print(
                f"\n[debug] step {step}: running {debug_n_infer} inferences "
                f"(only #1 will be executed):"
            )
            first_sliced_chunk = None
            with torch.no_grad():
                for i in range(debug_n_infer):
                    sliced = inner._get_action_trajectory(ob_prepared)  # (1, Ta, Da)
                    full = getattr(inner, "_last_action_chunk", None)   # (1, Tp, Da)
                    if i == 0:
                        first_sliced_chunk = sliced.detach().clone()

                    tag = "EXECUTED" if i == 0 else "inspection only"
                    print(f"[debug] step {step} inference {i+1}/{debug_n_infer} ({tag}):")

                    if mode_logger is not None and full is not None and clf_obs is not None:
                        mode_logger.reset()  # fresh prev_state per diagnostic call
                        mode_logger.log(
                            full[0], clf_obs, step_count=step,
                            est_total_steps=est_total_steps,
                        )
                    else:
                        print("  (no classifier loaded — pass --classifier to enable)")

            if first_sliced_chunk is not None:
                action_queue.clear()
                action_queue.extend(first_sliced_chunk[0])
            # Reset classifier state so the upcoming "real" step starts clean.
            if mode_logger is not None:
                mode_logger.reset()
            did_diagnostic = True

        # Detect whether this call will trigger a fresh diffusion inference.
        queue_was_empty = (
            action_queue is not None and len(action_queue) == 0
        )

        t0 = time.time()
        try:
            action = policy(ob=obs)
        except Exception as e:
            print(
                f"[rollout] policy() raised after {num_actions_inferred} "
                f"inferred action(s): {e} — aborting."
            )
            return "aborted"
        num_actions_inferred += 1
        infer_ms = (time.time() - t0) * 1000.0

        # A fresh chunk is "starting now" if either the policy itself just
        # inferred (queue_was_empty) or the diagnostic just queued chunk #1.
        if queue_was_empty or did_diagnostic:
            chunk_step = 1
            num_reinfers += 1
        else:
            chunk_step += 1

        # On a real (non-diagnostic) fresh inference, score the chunk with
        # the classifier. Diagnostic already logged N times above, so we
        # skip this branch when did_diagnostic is True to avoid duplicate
        # output for the same inference.
        if (mode_logger is not None and queue_was_empty
                and inner is not None and not did_diagnostic):
            chunk = getattr(inner, "_last_action_chunk", None)
            if chunk is not None:
                try:
                    chunk_norm = chunk[0]  # [B, Ta, Da] -> (Ta, Da)
                    # Env stacks the To most-recent consecutive frames on axis 0;
                    # keep them so ModeLogger.log scores on [s_(t-1), s_t].
                    jp = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)
                    gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                    mode_logger.log(
                        chunk_norm,
                        {
                            "robot0_joint_pos": torch.from_numpy(jp),
                            "robot0_gripper_qpos": torch.from_numpy(gq),
                        },
                        step_count=step,
                        est_total_steps=est_total_steps,
                    )
                except KeyError as e:
                    print(f"[mode] obs missing {e}; cannot log this step")
                except Exception as e:
                    print(f"[mode] log failed: {e}")

        # If we've executed exec_horizon actions from this chunk, discard the
        # rest so the next call re-infers from the latest observation.
        if can_truncate and chunk_step >= exec_horizon:
            action_queue.clear()
            chunk_step = 0

        print(
            f"[step {step:4d}/{max_steps}] infer={infer_ms:6.1f} ms | "
            f"actions={num_actions_inferred} | re-infers={num_reinfers} | "
            f"chunk_step={chunk_step}"
        )

        # Record this step (obs + state + about-to-execute action) BEFORE we
        # send the action to the robot. Matches the example_realrobot_demo.h5
        # convention where step t's obs/state precedes action[t].
        if saver is not None:
            try:
                saver.record_step(obs, np.asarray(action, dtype=np.float32))
            except Exception as e:
                print(f"[saver] record_step failed at step {step}: {e}")

        if exec_horizon == 0:
            # Inference-only mode: don't drive the robot, just refresh obs
            # (cameras stream; joint state stays put).
            obs = env.get_observation()
        else:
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

    print(
        f"[rollout] reached max_steps={max_steps} — done after "
        f"{num_actions_inferred} inferred action(s)."
    )
    return "done"


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def load_policy(ckpt_path: str, seed: Optional[int] = None):
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    print(f"[policy] loading checkpoint: {ckpt_path}")
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=ckpt_path, device=device, verbose=True
    )
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"[policy] set seed = {seed}")
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
    return policy, ckpt_dict, config


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model
    p.add_argument("--agent", type=str,
                   default="/home/jiuzl/robomimic_suite/robomimic/ckpts/last_ep36.pth",
                   help="path to robomimic .pth checkpoint")
    p.add_argument("--seed", type=int, default=None,
                   help="optional seed for numpy/torch")

    # Robot (forwarded to FR3RobotEnv)
    p.add_argument("--zmq-host", default="localhost",
                   help="ZMQ host for the robot server")
    p.add_argument("--zmq-port", type=int, default=5555,
                   help="ZMQ port for the robot server")
    p.add_argument("--step-duration", type=float, default=0.3,
                   help="duration in seconds for each Cartesian move (default: 0.6)")
    p.add_argument("--use-impedance", action="store_true",
                   help="use torque-based Cartesian impedance control "
                        "instead of position control")
    # Rollout loop
    p.add_argument("--max-steps", type=int, default=400,
                   help="max policy steps per rollout")
    p.add_argument("--exec-horizon", type=int, default=None,
                   help="number of actions to actually execute per diffusion "
                        "inference before re-inferring from a fresh observation. "
                        "Defaults to the checkpoint's algo.horizon.action_horizon "
                        "(i.e. unchanged behavior). Set lower for more reactive "
                        "control; higher values are clamped to action_horizon. "
                        "Pass 0 for inference-only mode: re-inference every step "
                        "without moving the robot (useful for classifier debugging).")
    p.add_argument("--classifier", type=str, default=None,
                   help="optional path to a mode classifier checkpoint "
                        "(mc_classifier_3way_best.pth / bin_classifier_2way_best.pth). "
                        "When set, prints softmax mode probabilities every time DP "
                        "infers a fresh action chunk. See ckpts/INFERENCE_CLASSIFIER_LOGGING.md.")
    p.add_argument("--est-total-steps", type=int, default=80,
                   help="typical rollout length used as the denominator for the "
                        "classifier's progress feature (default: 80)")
    p.add_argument("--debug-n-infer", type=int, default=1,
                   help="diagnostic: at the start of each rollout, run N "
                        "diffusion inferences on the SAME observation and print "
                        "each chunk + classifier output. Only the FIRST chunk is "
                        "actually executed; the others are inspection only. "
                        "Default 1 = no diagnostic, normal behavior.")
    p.add_argument("--save-data-dir", default=None,
                   help="if set, save each rollout's inputs (images + states + "
                        "actions) into one robomimic HDF5 per session "
                        "(realrobot_demo_<timestamp>.h5) matching the schema of "
                        "ckpts/example_realrobot_demo.h5. Mode is prompted "
                        "(left/middle/right) per rollout; masks are written at "
                        "session end.")
    p.add_argument("--save-data-default-mode", default=None,
                   choices=["left", "middle", "right"],
                   help="default mode tag used by --save-data-dir when running "
                        "with --auto-continue (no interactive prompt). "
                        "Ignored otherwise.")
    p.add_argument("--auto-continue", action="store_true",
                   help="don't prompt between rollouts, just keep going")
    p.add_argument("--prompt", default="",
                   help="(metadata only) task description label for video overlays / filenames")

    # Recording / visualisation
    p.add_argument("--save-dir", default=None,
                   help="if set, write one MP4 per rollout to this directory")
    p.add_argument("--record-fps", type=float, default=5.0,
                   help="recording frame rate in Hz (default: 5)")
    p.add_argument("--visualize", action="store_true",
                   help="show an OpenCV window with the agentview+oak frames "
                        "fed to the policy at each timestep")

    return p


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = build_parser().parse_args()

    # 1. Load policy + read shape_meta / horizon
    policy, ckpt_dict, config = load_policy(args.agent, seed=args.seed)
    shape_meta = ckpt_dict.get("shape_metadata")
    if shape_meta is None:
        raise RuntimeError(
            f"checkpoint {args.agent} has no 'shape_metadata' — required for local inference."
        )

    print("\n[policy] expected obs:")
    for k, shape in shape_meta["all_shapes"].items():
        print(f"   {k:30s} {tuple(shape)}")
    ckpt_action_horizon = int(config["algo"]["horizon"]["action_horizon"])
    print(f"[policy] observation_horizon = "
          f"{config['algo']['horizon']['observation_horizon']}")
    print(f"[policy] action_horizon (Ta from ckpt) = {ckpt_action_horizon}")

    # Resolve --exec-horizon against the checkpoint's Ta.
    if args.exec_horizon is None:
        exec_horizon = ckpt_action_horizon
        print(f"[policy] exec_horizon = {exec_horizon} (default = Ta)")
    elif args.exec_horizon < 0:
        raise ValueError(
            f"--exec-horizon must be >= 0, got {args.exec_horizon}"
        )
    elif args.exec_horizon == 0:
        exec_horizon = 0
        print(
            "[policy] exec_horizon = 0 — INFERENCE-ONLY MODE: the policy will "
            "re-infer every step but the robot will NOT move (env.step skipped, "
            "obs refreshed via env.get_observation())."
        )
    else:
        exec_horizon = args.exec_horizon
        if exec_horizon > ckpt_action_horizon:
            print(
                f"[policy] WARNING: --exec-horizon={exec_horizon} > Ta="
                f"{ckpt_action_horizon}; the diffusion policy only produces "
                f"{ckpt_action_horizon} actions per inference, so the queue "
                f"will drain naturally at Ta. Effective exec_horizon = "
                f"{ckpt_action_horizon}."
            )
        else:
            print(f"[policy] exec_horizon = {exec_horizon} "
                  f"(re-inferring every {exec_horizon} action(s))")

    # 1b. Optional mode classifier: instantiate and stash the chunk produced
    #     by each diffusion inference so run_single_rollout can score it.
    mode_logger = None
    if args.classifier is not None:
        inner = policy.policy
        clf_device = str(getattr(inner, "device", "cuda"))
        if "action_normalization_stats" not in ckpt_dict:
            raise RuntimeError(
                f"--classifier was set, but the DP checkpoint {args.agent} does not "
                f"contain 'action_normalization_stats'. The classifier needs these "
                f"scale/offset values to denormalize the action chunk before scoring."
            )
        mode_logger = ModeLogger(
            classifier_ckpt_path=args.classifier,
            ckpt_dict=ckpt_dict,
            device=clf_device,
        )

        # The classifier was trained on the FULL prediction-horizon chunk
        # (Tp×Da, e.g. 16×8=128), but _get_action_trajectory only returns the
        # post-slice Ta-step chunk (action_horizon, e.g. 8×8=64). To recover
        # the full pre-slice tensor, wrap noise_scheduler.step — its final
        # call's .prev_sample IS the complete naction (B, Tp, Da). Then patch
        # _get_action_trajectory to stash that pre-slice tensor.
        _last_naction = {"value": None}

        _orig_step = inner.noise_scheduler.step  # bound method

        def _wrapped_step(*args, _orig=_orig_step, _holder=_last_naction, **kwargs):
            result = _orig(*args, **kwargs)
            try:
                _holder["value"] = result.prev_sample.detach().clone()
            except Exception:
                pass
            return result

        inner.noise_scheduler.step = _wrapped_step

        _orig_get_action_trajectory = inner._get_action_trajectory

        def _patched_get_action_trajectory(obs_dict, goal_dict=None,
                                           _orig=_orig_get_action_trajectory,
                                           _target=inner,
                                           _holder=_last_naction):
            _holder["value"] = None  # cleared so we never reuse a stale chunk
            chunk = _orig(obs_dict, goal_dict)
            full = _holder["value"]
            try:
                _target._last_action_chunk = (
                    full if full is not None else chunk.detach().clone()
                )
            except Exception:
                _target._last_action_chunk = None
            return chunk

        inner._get_action_trajectory = _patched_get_action_trajectory
        inner._last_action_chunk = None

    # 2. Build the env (this also starts the cameras it needs)
    print(f"\n[env] initializing FR3EvalEnv (ZMQ {args.zmq_host}:{args.zmq_port}) ...")
    env = FR3EvalEnv(
        ckpt_dict=ckpt_dict,
        config=config,
        zmq_host=args.zmq_host,
        zmq_port=args.zmq_port,
        step_duration=args.step_duration,
        use_impedance=args.use_impedance,
    )

    # 3. Start the shared camera producer using env's pipelines, then hand
    #    it back to the env so get_image_obs reads from the cache.
    producer = FrameProducer(
        env.realsense_pipeline, env.realsense_align,
        env.oak_pipeline, getattr(env, "oak_output", None),
    )
    if env.realsense_pipeline is not None or env.oak_pipeline is not None:
        producer.start()
        env.attach_producer(producer)
    else:
        print("[env] no RGB cameras needed by this checkpoint")

    # 3b. Optional rollout-input saver (HDF5, robomimic schema).
    saver = None
    if args.save_data_dir:
        saver = RolloutSaver(save_dir=args.save_data_dir)

    # 4. Rollout numbering — pick up where save_dir left off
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

    # 5. Multi-rollout loop
    rollout_stats = {"success": 0, "total": 0}
    try:
        with KeyListener() as key_listener:
            print("\n>>> 'q' during a rollout = stop early; Ctrl-C = quit. <<<\n")
            while True:
                print(f"\n=== Rollout {rollout_idx} ===")

                # Reset the robot to home BEFORE opening the recorder so the
                # return-to-home motion (especially after an aborted rollout)
                # isn't captured in the MP4. env.reset() handles gripper-open
                # + move_to_joints + initial obs.
                policy.start_episode()
                initial_obs = env.reset()

                recorder = None
                if args.save_dir:
                    recorder = VideoRecorder(
                        save_dir=args.save_dir,
                        rollout_idx=rollout_idx,
                        producer=producer,
                        fps=args.record_fps,
                        prompt=args.prompt,
                    )
                    recorder.start()

                try:
                    status = run_single_rollout(
                        policy=policy,
                        env=env,
                        initial_obs=initial_obs,
                        max_steps=args.max_steps,
                        key_listener=key_listener,
                        recorder=recorder,
                        prompt=args.prompt,
                        visualize=args.visualize,
                        exec_horizon=exec_horizon,
                        mode_logger=mode_logger,
                        est_total_steps=args.est_total_steps,
                        debug_n_infer=args.debug_n_infer,
                        saver=saver,
                    )
                finally:
                    if recorder is not None:
                        recorder.close()

                rollout_idx += 1
                print(f"[rollout] finished status={status!r}")

                # Open gripper between rollouts (matches run_policy_real_robot.py)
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
                    # Flush this rollout to the h5 dataset using the default
                    # mode (required because there is no interactive prompt).
                    if saver is not None and saver.has_frames():
                        default_mode = args.save_data_default_mode or "left"
                        if args.save_data_default_mode is None:
                            print(
                                f"[saver] --auto-continue without "
                                f"--save-data-default-mode; defaulting to "
                                f"{default_mode!r}."
                            )
                        saver.end_rollout(mode=default_mode,
                                          source_file=f"dp_eval_rollout_{rollout_idx - 1}")
                    continue

                success = False
                if args.save_dir or saver is not None:
                    if saver is not None:
                        # Strict mode prompt — must be left/middle/right.
                        while True:
                            mode = prompt_line(
                                "\nWhich mode was this rollout? [left/middle/right] ",
                                key_listener,
                            )
                            if mode in RolloutSaver.VALID_MODES:
                                break
                            print(f"  invalid mode {mode!r}; "
                                  f"must be one of {RolloutSaver.VALID_MODES}.")
                    else:
                        mode = prompt_line(
                            "\nWhich mode was this rollout? ", key_listener
                        )
                    mode_tag = "".join(
                        c if c.isalnum() else "_" for c in mode
                    ).strip("_") or "unspecified"

                    success_ans = prompt_line(
                        "\nWas this rollout successful? [y/N]: ", key_listener
                    )
                    success = success_ans in ("y", "yes")
                    print(f"[rollout] mode={mode_tag!r} | "
                          f"{'SUCCESS' if success else 'FAILURE'}")

                    # Flush the rollout into the h5 file using the validated
                    # left/middle/right mode the user just typed.
                    if saver is not None and saver.has_frames():
                        saver.end_rollout(
                            mode=mode,
                            source_file=f"dp_eval_rollout_{rollout_idx - 1}"
                            + ("_success" if success else "_failure"),
                        )

                    if recorder is not None and os.path.exists(recorder.path):
                        base, ext = os.path.splitext(recorder.path)
                        new_path = (
                            f"{base}_{mode_tag}_"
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
        # Write mask/{left,middle,right,train,valid} groups to the rollout h5
        # (if we created one this session). Safe to call even if no demos
        # were saved — it just no-ops.
        if saver is not None:
            try:
                saver.finalize_h5()
            except Exception as e:
                print(f"[saver] finalize_h5 failed: {e}")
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
                  f"success rate {rollout_stats['success']}/{rollout_stats['total']} "
                  f"({sr:.1f}%)")
            print("=" * 50)


if __name__ == "__main__":
    main()
