"""
guided_eval.py — Same-classifier **guided diffusion** evaluation of a *local*
robomimic diffusion-policy checkpoint on the real Franka FR3.

This is the classifier-guidance analogue of ``dp_eval.py`` / ``bon_eval.py``. It
reuses all of dp_eval's robot/camera/recording infrastructure (``FR3EvalEnv``,
``FrameProducer``, ``VideoRecorder``, ``KeyListener``, ``RolloutSaver`` …) and
bon_eval's classifier loader / obs encoder, and only replaces the action
*selection* logic with the same-classifier guidance rule described in
``behavior_uncloning_exp/ddim_README.md`` (simulation reference:
``behavior_uncloning_exp/classifier_guided_dp_sim.py``).

At every denoising step of the policy's **existing, unchanged** sampler:

  1. run the frozen policy U-Net to predict epsilon;
  2. reconstruct the clean normalized estimate
     ``x0 = (x_t - sqrt(1-abar) * eps) / sqrt(abar)``;
  3. denormalize x0 *inside the autograd graph* and evaluate the frozen 3-way
     classifier's ``log P(target | state_window, denorm(x0), progress)``;
  4. take d log P / d x0, RMS-normalize it over the full ``[16, 8]`` input;
  5. ``x0_guided = x0 + 5e-5 * g_hat``;
  6. convert back to an epsilon prediction and hand *that* to the original
     scheduler's ordinary ``step``.

The policy, its scheduler (DDPM or DDIM — whichever the checkpoint configures),
its inference-step count, EMA selection, initial noise sampling and 8-action
execution timing are all left untouched. Guidance acts on the complete
``[1, 16, 8]`` prediction; the executed slice is still ``naction[:, 1:9]``.

Example::

    python guided_eval.py \\
        --agent ./realrobot_models/bottle_dp/foundation_3mode_ep96.pth \\
        --classifier ./realrobot_models/.../mc_classifier_3way_best.pth \\
        --target-mode right --guidance-strength 5e-5 \\
        --zmq-host localhost --zmq-port 5555 \\
        --max-steps 400 --save-dir ./eval_videos --log-dir ./guided_logs

Zero-strength correctness audit (ddim_README.md §5) — same seed, same obs, the
guided sampler at strength 0 must reproduce the original sampler tensor-by-tensor::

    python guided_eval.py --agent ... --classifier ... --zero-strength-audit
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Allow `import dp_eval` / `import bon_eval` when this file is run as a script
# from anywhere (both siblings live in this directory).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dp_eval import (  # noqa: E402
    FR3EvalEnv,
    FrameProducer,
    VideoRecorder,
    KeyListener,
    RolloutSaver,
    prompt_line,
    show_policy_input,
    load_policy,
)
from bon_eval import (  # noqa: E402
    MODE_NAMES,
    encode_obs_cond,
    load_mode_classifier,
    resolve_target_mode,
    sha256_of_file,
)


# Simulation formal-result guidance strength (ddim_README.md §1). Do NOT retune
# per target mode. This is NOT the DDIMScheduler.step ``eta`` argument.
GUIDANCE_STRENGTH = 0.00005


# ---------------------------------------------------------------------------
# Scheduler introspection — the sampler must use whatever the checkpoint
# configured (DDPM or DDIM) with its configured number of inference steps.
# ---------------------------------------------------------------------------
def num_inference_timesteps_of(algo) -> int:
    if algo.algo_config.ddpm.enabled:
        return int(algo.algo_config.ddpm.num_inference_timesteps)
    if algo.algo_config.ddim.enabled:
        return int(algo.algo_config.ddim.num_inference_timesteps)
    raise ValueError("Neither DDPM nor DDIM is enabled")


def check_scheduler_matches_config(algo) -> str:
    """Fail loudly if the live scheduler disagrees with the enabled config branch.

    Guards ddim_README.md §10 "calling a DDPM implementation guided DDIM, or
    vice versa": the reported method label and the step count are both derived
    from the config, so the actual scheduler object must agree with it.
    """
    actual = type(algo.noise_scheduler).__name__
    expected = "DDPMScheduler" if algo.algo_config.ddpm.enabled else "DDIMScheduler"
    if actual != expected:
        raise RuntimeError(
            f"scheduler/config mismatch: algo_config enables "
            f"{'ddpm' if algo.algo_config.ddpm.enabled else 'ddim'} (expected "
            f"{expected}) but algo.noise_scheduler is a {actual}. Reporting this "
            f"run would mislabel the method (ddim_README.md §10)."
        )
    return actual


# ---------------------------------------------------------------------------
# Original (unguided) sampler — a verbatim refactor of
# DiffusionPolicyUNet._get_action_trajectory's denoising loop, kept only so the
# zero-strength audit (ddim_README.md §5) has something to compare against.
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_original_sampler(algo, obs_cond, naction):
    nets = algo.ema.averaged_model if algo.ema is not None else algo.nets
    algo.noise_scheduler.set_timesteps(num_inference_timesteps_of(algo))
    for timestep in algo.noise_scheduler.timesteps:
        predicted_noise = nets["policy"]["noise_pred_net"](
            sample=naction,
            timestep=timestep,
            global_cond=obs_cond,
        )
        naction = algo.noise_scheduler.step(
            model_output=predicted_noise,
            timestep=timestep,
            sample=naction,
        ).prev_sample
    return naction


# ---------------------------------------------------------------------------
# Scheduler-preserving guided sampler (ddim_README.md §4).
#
# NOTE: never wrap this in torch.inference_mode() — torch.enable_grad() can
# override an outer no_grad context but it cannot override inference_mode.
# ---------------------------------------------------------------------------
def run_guided_sampler(
    algo,
    obs_cond,
    naction,
    classifier,
    state_window,
    progress,
    target_mode,
    action_scale,
    action_offset,
    guidance_strength,
    trace=None,
):
    """Denoise ``naction`` with same-classifier guidance at every step.

    Args:
        algo: DiffusionPolicyUNet (its ``noise_scheduler`` is used unchanged).
        obs_cond: [B, D] global conditioning from the unchanged obs encoder.
        naction: [B, Tp, Da] initial Gaussian noise (sampled by the caller).
        classifier: frozen mode classifier, eval mode, requires_grad_(False).
        state_window: [B, state_dim] raw two-consecutive-control-step states.
        progress: scalar episode progress in [0, 1].
        target_mode: class index to steer toward.
        action_scale/action_offset: [1, 1, Da] policy action denorm stats.
        guidance_strength: 5e-5 for reported runs; 0 for the identity audit.
        trace: optional dict; per-step diagnostics are appended to its lists.

    Returns:
        [B, Tp, Da] fully denoised normalized action trajectory.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "guided sampling cannot run inside torch.inference_mode() — "
            "torch.enable_grad() cannot override it (ddim_README.md §10)."
        )
    batch_size = naction.shape[0]
    nets = algo.ema.averaged_model if algo.ema is not None else algo.nets

    # The scheduler object and its step count are the checkpoint's own.
    algo.noise_scheduler.set_timesteps(num_inference_timesteps_of(algo))

    for timestep in algo.noise_scheduler.timesteps:
        sample = naction.detach()

        with torch.no_grad():
            predicted_noise = nets["policy"]["noise_pred_net"](
                sample=sample,
                timestep=timestep,
                global_cond=obs_cond,
            )

        if guidance_strength == 0:
            # Exact zero-strength identity audit: bypass ALL of the
            # reconstruct-and-recompute arithmetic so the tensor handed to the
            # scheduler is bit-identical to the original sampler's.
            guided_noise = predicted_noise
        else:
            timestep_index = int(timestep)
            alpha_bar = algo.noise_scheduler.alphas_cumprod[timestep_index].to(
                device=sample.device, dtype=sample.dtype
            )
            sqrt_alpha = alpha_bar.sqrt()
            sqrt_one_minus = (1.0 - alpha_bar).sqrt()
            clean_norm = (
                (sample - sqrt_one_minus * predicted_noise) / sqrt_alpha
            ).detach()

            with torch.enable_grad():
                clean_norm.requires_grad_(True)
                # Denormalization stays INSIDE the graph: the classifier was
                # trained on raw absolute joint/gripper targets, and autograd
                # maps its gradient back into normalized policy coordinates.
                clean_raw = clean_norm * action_scale + action_offset
                logits = classifier(
                    state_window,
                    clean_raw.reshape(batch_size, -1),
                    torch.full(
                        (batch_size,),
                        float(progress),
                        device=sample.device,
                        dtype=torch.float32,
                    ),
                )
                target_log_probability = F.log_softmax(logits, dim=-1)[:, target_mode]
                gradient_norm_space = torch.autograd.grad(
                    target_log_probability.sum(), clean_norm
                )[0]

            # RMS over the FULL [Tp, Da] classifier input — not just the
            # executable 8-step slice.
            gradient_rms = (
                gradient_norm_space.square().mean(dim=(1, 2), keepdim=True).sqrt()
            )
            guided_clean_norm = (
                clean_norm.detach()
                + guidance_strength
                * gradient_norm_space.detach()
                / (gradient_rms + 1e-8)
            )
            # No explicit clamp here: the scheduler's own clipping behavior and
            # the policy's final clipping are preserved as-is.
            guided_noise = (sample - sqrt_alpha * guided_clean_norm) / sqrt_one_minus

            if trace is not None:
                trace["classifier_target_probability_before_each_step"].append(
                    float(target_log_probability.detach().exp().mean().item())
                )
                trace["gradient_rms_before_each_step"].append(
                    float(gradient_rms.detach().mean().item())
                )
                trace["max_abs_guided_clean_before_each_step"].append(
                    float(guided_clean_norm.detach().abs().max().item())
                )

        with torch.no_grad():
            naction = algo.noise_scheduler.step(
                model_output=guided_noise,
                timestep=timestep,
                sample=sample,
            ).prev_sample

    return naction


# ---------------------------------------------------------------------------
# Guided steering policy. Wraps a RolloutPolicy and owns an 8-action deque.
# Replans (encode -> guided denoise -> slice) only when the deque is empty;
# returns one *denormalized* raw action per control-step call.
# ---------------------------------------------------------------------------
class GuidedSteering:
    def __init__(
        self,
        rollout_policy,
        classifier,
        clf_checkpoint,
        ckpt_dict,
        target_mode: int,
        guidance_strength: float,
        expected_episode_actions: int,
        device: str,
    ):
        self.rollout_policy = rollout_policy
        self.algo = rollout_policy.policy  # DiffusionPolicyUNet
        self.classifier = classifier
        self.target_mode = int(target_mode)
        self.guidance_strength = float(guidance_strength)
        self.expected_episode_actions = int(expected_episode_actions)
        self.device = device

        self.n_classes = clf_checkpoint["n_classes"]
        self.state_dim = clf_checkpoint["state_dim"]              # 16
        self.action_dim_flat = clf_checkpoint["action_dim_flat"]  # 128
        self.label_names = MODE_NAMES if self.n_classes == 3 else ["L", "R"]
        assert 0 <= self.target_mode < self.n_classes, (
            f"target_mode {self.target_mode} out of range for "
            f"{self.n_classes}-way classifier"
        )

        # Action (de)normalization stats from the foundation checkpoint. The
        # policy denoises normalized actions; the classifier and the robot both
        # need raw absolute joint/gripper targets.
        stats = ckpt_dict["action_normalization_stats"]["actions"]
        self.action_scale = torch.as_tensor(
            np.asarray(stats["scale"]), device=device, dtype=torch.float32
        ).reshape(1, 1, -1)   # [1, 1, Da]
        self.action_offset = torch.as_tensor(
            np.asarray(stats["offset"]), device=device, dtype=torch.float32
        ).reshape(1, 1, -1)   # [1, 1, Da]
        self.action_dim = self.action_scale.shape[-1]

        # Guard 1: we denormalize as (x*scale+offset), matching robomimic's
        # unnormalize_dict for plain min-max/gaussian actions. We do NOT
        # replicate RolloutPolicy.__call__'s runtime action conversions (e.g.
        # rot_6d -> axis-angle), which also change dimensionality.
        action_config = self.algo.global_config.train.action_config
        for key in action_config:
            fmt = action_config[key].get("format", None)
            if fmt is not None:
                raise NotImplementedError(
                    f"Guided action denormalization does not support action "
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

        # Frozen policy: no parameter gradients should ever accumulate.
        for parameter in self.algo.nets.parameters():
            parameter.requires_grad_(False)
        if self.algo.ema is not None:
            for parameter in self.algo.ema.averaged_model.parameters():
                parameter.requires_grad_(False)

        # Guard 3: the live scheduler must match the enabled config branch, so
        # a DDPM run can never be reported as guided DDIM (or vice versa).
        self.scheduler_class = check_scheduler_matches_config(self.algo)
        self.num_inference_timesteps = num_inference_timesteps_of(self.algo)

        # Guard 4: make the executed slice auditable. robomimic executes
        # naction[:, To-1 : To-1+Ta] — indices 1:9 for To=2, Ta=8 — NOT 0:8.
        To = self.algo.algo_config.horizon.observation_horizon
        self.exec_start = To - 1
        self.exec_end = self.exec_start + self.algo.algo_config.horizon.action_horizon
        print(
            f"[guided] scheduler={self.scheduler_class} "
            f"steps={self.num_inference_timesteps} (both taken from the "
            f"checkpoint, unchanged)"
        )
        print(
            f"[guided] guiding the FULL [1, {Tp}, {self.action_dim}] prediction; "
            f"executing naction[:, {self.exec_start}:{self.exec_end}]"
        )

        # Per-episode state.
        self.action_deque = deque()
        self.previous_control_state = None
        self.executed_action_count = 0
        # Populated on each replan for the rollout loop to log.
        self.last_replan_info = None
        # One-shot gradient-direction check (ddim_README.md §8.6).
        self.pending_direction_check = False

    def reset(self):
        """Clear per-episode buffers. Call once at the start of every episode."""
        self.action_deque.clear()
        self.previous_control_state = None
        self.executed_action_count = 0
        self.last_replan_info = None

    # -- classifier state window (ddim_README.md §6) --------------------------
    def _build_state_window(self, raw_obs):
        """Two consecutive control-step states [s_(t-1), s_t] as a [1, 16] tensor.

        Updates ``previous_control_state`` once per control-step call (including
        calls that only pop a queued action), so a replan sees genuinely
        consecutive control steps rather than states 8 actions apart.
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
        assert state_window.shape[1] == self.state_dim, (
            f"classifier expects state_dim={self.state_dim} but state window "
            f"is {tuple(state_window.shape)}"
        )
        return state_window

    # -- one control step ----------------------------------------------------
    def __call__(self, raw_obs):
        """Return one raw (denormalized) action for the current control step."""
        # Refresh the classifier's two-frame window every control step, and grab
        # the window we'd use if this call triggers a replan.
        state_window = self._build_state_window(raw_obs)

        if len(self.action_deque) == 0:
            self._replan(raw_obs, state_window)

        action_raw = self.action_deque.popleft()
        self.executed_action_count += 1
        return action_raw

    def _replan(self, raw_obs, state_window):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()

        Tp = self.algo.algo_config.horizon.prediction_horizon
        Ta = self.algo.algo_config.horizon.action_horizon

        # 1) encode the observation ONCE with the unchanged encoder.
        prepared = self.rollout_policy._prepare_observation(raw_obs)
        obs_cond = encode_obs_cond(self.algo, prepared)  # [1, D]

        # 2) physical control-step progress (not the replan index).
        progress = min(
            self.executed_action_count / max(self.expected_episode_actions, 1), 1.0
        )

        # 3) initial noise, exactly as the original sampler draws it.
        with torch.no_grad():
            naction = torch.randn((1, Tp, self.action_dim), device=self.algo.device)

        trace = {
            "classifier_target_probability_before_each_step": [],
            "gradient_rms_before_each_step": [],
            "max_abs_guided_clean_before_each_step": [],
        }

        # 4) guided denoising with the checkpoint's own scheduler / step count.
        full_naction = run_guided_sampler(
            algo=self.algo,
            obs_cond=obs_cond,
            naction=naction,
            classifier=self.classifier,
            state_window=state_window,
            progress=progress,
            target_mode=self.target_mode,
            action_scale=self.action_scale,
            action_offset=self.action_offset,
            guidance_strength=self.guidance_strength,
            trace=trace,
        )
        assert full_naction.shape == (1, Tp, self.action_dim)

        # 5) preserve the original slice: naction[:, To-1 : To-1+Ta] (1:9).
        executable_norm = full_naction[:, self.exec_start:self.exec_end]
        assert executable_norm.shape == (1, Ta, self.action_dim)

        # 6) denormalize the executable slice exactly once.
        with torch.no_grad():
            executable_raw = (
                executable_norm[0] * self.action_scale[0] + self.action_offset[0]
            )
        raw_np = executable_raw.detach().cpu().numpy().astype(np.float32)

        # Safety: raw joint targets must be finite before anything moves.
        if not np.all(np.isfinite(raw_np)):
            raise RuntimeError("guided sampler produced non-finite raw action targets")

        self.action_deque.clear()
        for a in raw_np:
            self.action_deque.append(a)

        # Optional one-shot check that the update increases log P(target).
        direction_check = None
        if self.pending_direction_check:
            direction_check = self._check_gradient_direction(
                full_naction.detach(), state_window, progress
            )
            self.pending_direction_check = False

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.time() - t0) * 1000.0

        # Post-hoc classifier read-out of the final guided trajectory, for the
        # per-replan log only (it does not affect control).
        with torch.no_grad():
            final_probs = F.softmax(
                self.classifier(
                    state_window,
                    (full_naction * self.action_scale + self.action_offset).reshape(1, -1),
                    torch.full((1,), float(progress), device=self.device,
                               dtype=torch.float32),
                ),
                dim=-1,
            )[0].cpu().numpy()

        self.last_replan_info = {
            "executed_action_count": int(self.executed_action_count),
            "progress": float(progress),
            "replan_latency_ms": float(latency_ms),
            "classifier_target_probability_before_each_step":
                trace["classifier_target_probability_before_each_step"],
            "gradient_rms_before_each_step": trace["gradient_rms_before_each_step"],
            "max_abs_guided_clean_before_each_step":
                trace["max_abs_guided_clean_before_each_step"],
            "final_action_min": float(raw_np.min()),
            "final_action_max": float(raw_np.max()),
            "final_target_probability": float(final_probs[self.target_mode]),
            "final_all_class_probabilities": final_probs.tolist(),
            "gradient_direction_check": direction_check,
        }

        probs_str = " ".join(
            f"P({n})={p:.3f}" for n, p in zip(self.label_names, final_probs)
        )
        first_p = trace["classifier_target_probability_before_each_step"]
        traj_str = (
            f"P(target) {first_p[0]:.3f}->{first_p[-1]:.3f} " if first_p else ""
        )
        print(
            f"  [guided] replan @ exec={self.executed_action_count:3d} "
            f"prog={progress:.2f} eps={self.guidance_strength:g} "
            f"{traj_str}[{probs_str}] "
            f"act=[{raw_np.min():.3f},{raw_np.max():.3f}] "
            f"{latency_ms:6.1f} ms"
        )

    # -- ddim_README.md §8.6 --------------------------------------------------
    def _check_gradient_direction(self, clean_norm, state_window, progress):
        """Verify a small positive step along g_hat increases log P(target)."""
        def log_p(x):
            logits = self.classifier(
                state_window,
                (x * self.action_scale + self.action_offset).reshape(x.shape[0], -1),
                torch.full((x.shape[0],), float(progress), device=x.device,
                           dtype=torch.float32),
            )
            return F.log_softmax(logits, dim=-1)[:, self.target_mode]

        x = clean_norm.clone().detach().requires_grad_(True)
        with torch.enable_grad():
            before = log_p(x)
            gradient = torch.autograd.grad(before.sum(), x)[0]
        rms = gradient.square().mean(dim=(1, 2), keepdim=True).sqrt()
        # Use a step large enough to clear float noise; direction is what matters.
        step = 1e-2
        with torch.no_grad():
            after = log_p(x.detach() + step * gradient / (rms + 1e-8))
        before_v = float(before.detach().item())
        after_v = float(after.item())
        ok = after_v > before_v
        print(
            f"  [check] gradient direction: log P(target) "
            f"{before_v:.6f} -> {after_v:.6f} (step={step:g}) "
            f"{'OK' if ok else 'FAILED'}"
        )
        return {"before": before_v, "after": after_v, "step": step, "ok": bool(ok)}


# ---------------------------------------------------------------------------
# Zero-strength identity audit (ddim_README.md §5). With the same scheduler,
# step count, initial noise, RNG state and observation, the strength-0 guided
# path must reproduce the original sampler tensor-by-tensor.
# ---------------------------------------------------------------------------
def zero_strength_audit(guided: GuidedSteering, raw_obs, atol: float = 0.0) -> bool:
    algo = guided.algo
    Tp = algo.algo_config.horizon.prediction_horizon

    prepared = guided.rollout_policy._prepare_observation(raw_obs)
    obs_cond = encode_obs_cond(algo, prepared)
    state_window = guided._build_state_window(raw_obs)

    cpu_rng = torch.get_rng_state()
    cuda_rng = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )

    def fresh_noise():
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        return torch.randn((1, Tp, guided.action_dim), device=algo.device)

    original = run_original_sampler(algo, obs_cond, fresh_noise())
    zero_guided = run_guided_sampler(
        algo=algo,
        obs_cond=obs_cond,
        naction=fresh_noise(),
        classifier=guided.classifier,
        state_window=state_window,
        progress=0.0,
        target_mode=guided.target_mode,
        action_scale=guided.action_scale,
        action_offset=guided.action_offset,
        guidance_strength=0.0,
    )

    max_abs_diff = float((original - zero_guided).abs().max().item())
    identical = bool(torch.equal(original, zero_guided))
    passed = identical or max_abs_diff <= atol
    print("\n" + "=" * 60)
    print("[audit] zero-strength identity (ddim_README.md §5)")
    print(f"[audit] scheduler       : {guided.scheduler_class}")
    print(f"[audit] inference steps : {guided.num_inference_timesteps}")
    print(f"[audit] max |diff|      : {max_abs_diff:.3e}")
    print(f"[audit] tensor-identical: {identical}")
    print(f"[audit] RESULT          : {'PASS' if passed else 'FAIL'}")
    print("=" * 60 + "\n")

    # Parameter gradients must not have accumulated anywhere (§8.8).
    leaked = [
        name for name, p in list(algo.nets.named_parameters())
        + list(guided.classifier.named_parameters())
        if p.grad is not None
    ]
    if leaked:
        print(f"[audit] WARNING: {len(leaked)} parameter(s) accumulated .grad, "
              f"e.g. {leaked[:3]}")
    else:
        print("[audit] no parameter gradients accumulated — OK\n")
    return passed


# ---------------------------------------------------------------------------
# Per-replan CSV logger (ddim_README.md §7).
# ---------------------------------------------------------------------------
class ReplanLogger:
    FIELDS = [
        "episode_id", "target_mode", "guidance_strength",
        "scheduler_class", "num_inference_timesteps",
        "executed_action_count", "progress", "replan_latency_ms",
        "classifier_target_probability_before_each_step",
        "gradient_rms_before_each_step",
        "max_abs_guided_clean_before_each_step",
        "final_action_min", "final_action_max",
        "final_target_probability",
    ]

    def __init__(self, log_dir: str, run_meta: dict):
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(log_dir, f"guided_replans_{ts}.csv")
        self.meta_path = os.path.join(log_dir, f"guided_run_{ts}.json")
        with open(self.meta_path, "w") as f:
            json.dump(run_meta, f, indent=2)
        self._f = open(self.csv_path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
        self._w.writeheader()
        self._f.flush()
        print(f"[log] per-replan CSV -> {self.csv_path}")
        print(f"[log] run metadata   -> {self.meta_path}")

    def log(self, episode_id, target_mode, guidance_strength,
            scheduler_class, num_inference_timesteps, info: dict):
        self._w.writerow({
            "episode_id": episode_id,
            "target_mode": target_mode,
            "guidance_strength": f"{guidance_strength:g}",
            "scheduler_class": scheduler_class,
            "num_inference_timesteps": num_inference_timesteps,
            "executed_action_count": info["executed_action_count"],
            "progress": f"{info['progress']:.4f}",
            "replan_latency_ms": f"{info['replan_latency_ms']:.3f}",
            "classifier_target_probability_before_each_step":
                json.dumps([round(v, 6) for v in
                            info["classifier_target_probability_before_each_step"]]),
            "gradient_rms_before_each_step":
                json.dumps([round(v, 9) for v in
                            info["gradient_rms_before_each_step"]]),
            "max_abs_guided_clean_before_each_step":
                json.dumps([round(v, 6) for v in
                            info["max_abs_guided_clean_before_each_step"]]),
            "final_action_min": f"{info['final_action_min']:.6f}",
            "final_action_max": f"{info['final_action_max']:.6f}",
            "final_target_probability": f"{info['final_target_probability']:.6f}",
        })
        self._f.flush()

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Rollout loop (guided). Mirrors bon_eval.run_single_rollout_bon but drives the
# GuidedSteering policy and logs every replan.
# ---------------------------------------------------------------------------
def run_single_rollout_guided(
    guided: GuidedSteering,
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
    """Run one guided rollout. Returns 'done' or 'aborted'.

    The caller resets the env and calls ``guided.reset()`` before this function.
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

        queue_was_empty = len(guided.action_deque) == 0

        t0 = time.time()
        try:
            action = guided(obs)  # raw denormalized 8-dim action
        except Exception as e:
            print(f"[rollout] guided steering raised after {num_actions} "
                  f"action(s): {e} — aborting.")
            return "aborted"
        num_actions += 1
        call_ms = (time.time() - t0) * 1000.0

        # A replan happened iff the queue was empty at the start of this call.
        if queue_was_empty:
            num_replans += 1
            if replan_logger is not None and guided.last_replan_info is not None:
                replan_logger.log(
                    episode_id=episode_id,
                    target_mode=guided.label_names[guided.target_mode],
                    guidance_strength=guided.guidance_strength,
                    scheduler_class=guided.scheduler_class,
                    num_inference_timesteps=guided.num_inference_timesteps,
                    info=guided.last_replan_info,
                )

        print(
            f"[step {step:4d}/{max_steps}] call={call_ms:6.1f} ms | "
            f"actions={num_actions} | replans={num_replans} | "
            f"queue={len(guided.action_deque)}"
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

    # Model + guidance assets
    p.add_argument("--agent", type=str, required=True,
                   help="path to the foundation robomimic .pth checkpoint "
                        "(e.g. bottle_dp/foundation_3mode_ep96.pth)")
    p.add_argument("--classifier", type=str, required=True,
                   help="path to the 3-way mode classifier "
                        "(mc_classifier_3way_best.pth)")
    p.add_argument("--target-mode", type=str, default="right",
                   help="target mode to steer toward: name (left/middle/right) "
                        "or class id (0/1/2). Default: right.")
    p.add_argument("--guidance-strength", type=float, default=GUIDANCE_STRENGTH,
                   help=f"classifier guidance strength (default: "
                        f"{GUIDANCE_STRENGTH:g}, the simulation formal-result "
                        f"value — do NOT retune per target mode). Pass 0 for "
                        f"the identity audit. This is NOT DDIM's eta.")
    p.add_argument("--expected-episode-actions", type=int, default=90,
                   help="fixed episode-length estimate used as the denominator "
                        "for the classifier's progress feature. Keep fixed "
                        "across methods and target modes. Default: 90.")
    p.add_argument("--seed", type=int, default=None,
                   help="optional seed for numpy/torch")

    # Validation (ddim_README.md §5 / §8)
    p.add_argument("--zero-strength-audit", action="store_true",
                   help="before any robot motion, run the strength-0 guided "
                        "sampler and the original sampler on the same "
                        "observation, seed and initial noise, and report "
                        "whether they are tensor-identical. Then exit.")
    p.add_argument("--audit-atol", type=float, default=0.0,
                   help="tolerance for the zero-strength audit (default: 0 = "
                        "require exact equality)")
    p.add_argument("--check-gradient-direction", action="store_true",
                   help="on the first replan, verify that a small positive step "
                        "along the normalized gradient increases log P(target)")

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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = build_parser().parse_args()
    target_mode = resolve_target_mode(args.target_mode)
    if args.guidance_strength < 0:
        raise ValueError("--guidance-strength must be nonnegative")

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
            f"needed to denormalize actions for the classifier and the robot."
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

    # 2. Load the 3-way mode classifier (frozen; input grads still flow).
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

    # 4. Guided steering policy.
    guided = GuidedSteering(
        rollout_policy=policy,
        classifier=classifier,
        clf_checkpoint=clf_checkpoint,
        ckpt_dict=ckpt_dict,
        target_mode=target_mode,
        guidance_strength=args.guidance_strength,
        expected_episode_actions=args.expected_episode_actions,
        device=device,
    )
    guided.pending_direction_check = args.check_gradient_direction

    # Method label carries the scheduler the checkpoint actually configures
    # (e.g. "Same-classifier guided DDPM-100"), per ddim_README.md §9.
    scheduler_tag = guided.scheduler_class.replace("Scheduler", "").upper()
    method_label = (
        f"Same-classifier guided {scheduler_tag}-{guided.num_inference_timesteps}"
    )
    run_meta = {
        "method": method_label,
        "agent_path": os.path.abspath(args.agent),
        "agent_sha256": agent_sha,
        "classifier_path": os.path.abspath(args.classifier),
        "classifier_sha256": clf_sha,
        "target_mode": MODE_NAMES[target_mode],
        "target_mode_id": target_mode,
        "guidance_strength": args.guidance_strength,
        "scheduler_class": guided.scheduler_class,
        "num_inference_timesteps": guided.num_inference_timesteps,
        "expected_episode_actions": args.expected_episode_actions,
        "classifier_val_acc": float(clf_checkpoint.get("val_acc", float("nan"))),
        "timestamp": datetime.now().isoformat(),
    }
    print(
        f"\n[guided] {method_label} | "
        f"target_mode={MODE_NAMES[target_mode]} (id={target_mode}) | "
        f"strength={args.guidance_strength:g} | "
        f"expected_episode_actions={args.expected_episode_actions}"
    )
    if args.guidance_strength == 0:
        print("[guided] strength is 0 — this run is an identity audit, not a "
              "reported guided run.")
    elif args.guidance_strength != GUIDANCE_STRENGTH:
        # ddim_README.md §10: do not tune a different strength per target mode.
        print(
            f"[guided] WARNING: strength {args.guidance_strength:g} differs from "
            f"the fixed simulation formal-result value {GUIDANCE_STRENGTH:g}. "
            f"Reported guided runs must use exactly {GUIDANCE_STRENGTH:g} for "
            f"left, middle AND right — do not retune per target mode."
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

    # 6b. Zero-strength identity audit — runs before any robot motion and exits.
    if args.zero_strength_audit:
        try:
            policy.start_episode()
            guided.reset()
            audit_obs = env.get_observation()
            passed = zero_strength_audit(guided, audit_obs, atol=args.audit_atol)
        finally:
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
        raise SystemExit(0 if passed else 1)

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
                      f"(target={MODE_NAMES[target_mode]}, "
                      f"eps={args.guidance_strength:g}) ===")

                # Reset policy + robot BEFORE opening the recorder. Clearing the
                # action deque, previous-state buffer and action counter happens
                # in guided.reset().
                policy.start_episode()
                guided.reset()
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
                    status = run_single_rollout_guided(
                        guided=guided,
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
                            source_file=f"guided_rollout_{rollout_idx - 1}",
                        )
                    continue

                # Interactive labeling. Physical mode / success come from the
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
                            source_file=f"guided_rollout_{rollout_idx - 1}"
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
            print(f"[guided] {method_label} | target={MODE_NAMES[target_mode]} | "
                  f"strength={args.guidance_strength:g}")
            print(f"Completed {rollout_stats['total']} rollout(s) | "
                  f"success rate {rollout_stats['success']}/"
                  f"{rollout_stats['total']} ({sr:.1f}%)")
            print("=" * 50)


if __name__ == "__main__":
    main()
