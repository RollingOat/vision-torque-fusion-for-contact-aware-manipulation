"""
dp_perturb_debug.py — initial-state perturbation sensitivity test for a
robomimic diffusion-policy checkpoint + optional mode classifier.

Workflow:
  1. Load DP + (optional) mode classifier.
  2. ``env.reset()`` to bring the FR3 to the env's home pose.
  3. Interactive loop:
       a) Prompt you for a perturbation magnitude in degrees (or 'q' to quit).
       b) Sample independent uniform noise in [-mag, +mag]° for each of the
          7 joints and command the robot to ``home + noise``.
       c) Capture one fresh observation.
       d) Run N diffusion inferences on it (default 10). Classify each
          inferred action chunk with the mode classifier.
       e) Print mean / std of P(class) across the N inferences plus the
          argmax distribution, so you can see how a tiny home perturbation
          shifts the policy's "decided" mode.
       f) Move back to home and loop.

FR3 joint repeatability is typically <0.05°, so 0.1° sits at the noise floor
and 0.5° is clearly above it — both are useful test points.

Most of the heavy lifting (ModeLogger, FR3EvalEnv, FrameProducer, the
``_get_action_trajectory`` monkey-patch) is reused from ``dp_eval.py``.

Example:
    python dp_perturb_debug.py \\
        --agent /path/to/dp.pth \\
        --classifier /path/to/bin_classifier_2way_best.pth \\
        --n-infer 10 \\
        --zmq-host localhost --zmq-port 5555
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

# Match the sys.path trick from dp_eval.py so we can pull FR3EvalEnv etc.
_RCC_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "..", "..", "robot_camera_control")
)
if os.path.isdir(_RCC_DIR) and _RCC_DIR not in sys.path:
    sys.path.insert(0, _RCC_DIR)

# Reuse classes and the policy loader from dp_eval.py. dp_eval lives in the
# same directory and has an __main__ guard, so importing it is safe.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dp_eval import (  # noqa: E402
    FR3EvalEnv,
    FrameProducer,
    ModeLogger,
    load_policy,
)


# ---------------------------------------------------------------------------
# Chunk-capture monkey-patch — same idea as dp_eval.py: wrap
# noise_scheduler.step so the final pre-slice naction (B, Tp, Da) lands on
# inner._last_action_chunk, then patch _get_action_trajectory to read it.
# This lets us feed the FULL Tp chunk to the classifier (matches what it was
# trained on, not just the Ta exec slice).
# ---------------------------------------------------------------------------
def patch_policy_chunk_capture(policy):
    inner = policy.policy
    _holder = {"value": None}

    _orig_step = inner.noise_scheduler.step

    def _wrapped_step(*args, _orig=_orig_step, _h=_holder, **kwargs):
        result = _orig(*args, **kwargs)
        try:
            _h["value"] = result.prev_sample.detach().clone()
        except Exception:
            pass
        return result

    inner.noise_scheduler.step = _wrapped_step

    _orig_get = inner._get_action_trajectory

    def _patched(obs_dict, goal_dict=None,
                 _orig=_orig_get, _target=inner, _h=_holder):
        _h["value"] = None
        chunk = _orig(obs_dict, goal_dict)
        full = _h["value"]
        try:
            _target._last_action_chunk = (
                full if full is not None else chunk.detach().clone()
            )
        except Exception:
            _target._last_action_chunk = None
        return chunk

    inner._get_action_trajectory = _patched
    inner._last_action_chunk = None
    return inner


# ---------------------------------------------------------------------------
# Interactive prompt
# ---------------------------------------------------------------------------
def prompt_noise_magnitude():
    """Return (max_deg, label) or (None, 'quit') or (None, 'invalid')."""
    print("\nSelect perturbation magnitude:")
    print("  0)  no perturbation (baseline at home)")
    print("  1)  0.05° per joint (uniform [-0.05, +0.05])")
    print("  2)  0.1°  per joint (uniform [-0.1,  +0.1])")
    print("  3)  0.5°  per joint (uniform [-0.5,  +0.5])")
    print("  4)  custom magnitude (positive float in degrees)")
    print("  q)  quit")
    ans = input("Choice: ").strip().lower()
    if ans in ("q", "quit", "exit"):
        return None, "quit"
    if ans == "0":
        return 0.0, "baseline"
    if ans == "1":
        return 0.05, "0.05deg"
    if ans == "2":
        return 0.1, "0.1deg"
    if ans == "3":
        return 0.5, "0.5deg"
    if ans == "4":
        try:
            val = float(input("Custom magnitude in degrees: ").strip())
            if val < 0:
                raise ValueError("must be >= 0")
            return val, f"{val:g}deg"
        except ValueError as e:
            print(f"  bad input: {e}")
            return None, "invalid"
    print(f"  unrecognized choice {ans!r}")
    return None, "invalid"


# ---------------------------------------------------------------------------
# Build a single fresh observation from the env. The env keeps a deque of the
# last To frames; after moving to a new pose we need To consecutive reads to
# fully replace the deque contents with the new pose's data (otherwise
# trailing entries are from the old pose).
# ---------------------------------------------------------------------------
def refresh_obs(env: FR3EvalEnv):
    To = getattr(env, "To", None) or 2
    for _ in range(To):
        obs = env.get_observation()
    return obs


# ---------------------------------------------------------------------------
# One perturbation trial: noise -> move -> obs -> N inferences -> summarize.
# ---------------------------------------------------------------------------
def run_trial(
    policy,
    env: FR3EvalEnv,
    mode_logger,
    home_joints: np.ndarray,
    max_deg: float,
    n_infer: int,
    est_total_steps: int,
    rng: np.random.Generator,
    settle_s: float,
    speed_factor: float,
):
    # Sample noise in degrees, convert to radians, build target.
    if max_deg > 0:
        noise_deg = rng.uniform(-max_deg, max_deg, size=7)
    else:
        noise_deg = np.zeros(7)
    noise_rad = np.deg2rad(noise_deg)
    target = home_joints + noise_rad

    print("\n[perturb] noise per joint (deg): " +
          ", ".join(f"{d:+.3f}" for d in noise_deg))
    print("[perturb] target joints     (rad): " +
          ", ".join(f"{j:+.4f}" for j in target))

    # Drive the robot to the perturbed pose.
    try:
        env.robot.move_to_joints(target, speed_factor=speed_factor)
    except Exception as e:
        print(f"[perturb] move_to_joints failed: {e}")
        return None

    time.sleep(settle_s)

    # How well did we actually reach it? Useful so you know whether 0.05°
    # noise is even physically meaningful vs. servo error.
    actual = np.asarray(env.robot.get_joint_positions(), dtype=float)
    reach_err_deg = np.rad2deg(actual - target)
    print("[perturb] actual joints     (rad): " +
          ", ".join(f"{j:+.4f}" for j in actual))
    print("[perturb] reach error       (deg): " +
          ", ".join(f"{d:+.3f}" for d in reach_err_deg))

    # Refresh the env's To-stack so all frames reflect the new pose.
    obs = refresh_obs(env)

    # Prepare for direct inference: prepare obs once, build classifier inputs.
    ob_prepared = policy._prepare_observation(obs)

    clf_obs = None
    try:
        jp = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)
        gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
        if jp.ndim == 2:
            jp = jp[-1]
        if gq.ndim == 2:
            gq = gq[-1]
        clf_obs = {
            "robot0_joint_pos": torch.from_numpy(jp),
            "robot0_gripper_qpos": torch.from_numpy(gq),
        }
    except KeyError as e:
        print(f"[perturb] obs missing {e}; classifier scoring will be skipped.")

    # Clear the policy's queues so each trial is independent.
    policy.start_episode()
    inner = policy.policy

    print(f"\n[infer] running {n_infer} diffusion inferences on the same obs...")
    all_probs = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(n_infer):
            inner._get_action_trajectory(ob_prepared)
            full = getattr(inner, "_last_action_chunk", None)
            if mode_logger is None or full is None or clf_obs is None:
                continue
            mode_logger.reset()  # fresh prev_state per trial inference
            probs = mode_logger.log(
                full[0], clf_obs, step_count=0,
                est_total_steps=est_total_steps,
            )
            if probs is not None:
                all_probs.append(probs)
    dt_ms = (time.time() - t0) * 1000.0
    print(f"[infer] done in {dt_ms:.1f} ms total "
          f"({dt_ms / max(n_infer, 1):.1f} ms/inf)")

    if not all_probs:
        print("[summary] no classifier results — pass --classifier to see "
              "mode probabilities.")
        return None

    all_probs = np.stack(all_probs)  # (n_infer, n_classes)
    labels = mode_logger.label_names
    mean = all_probs.mean(axis=0)
    std = all_probs.std(axis=0)
    argmax_counts = np.bincount(all_probs.argmax(axis=1),
                                minlength=len(labels))

    print("\n=== classifier summary (across "
          f"{all_probs.shape[0]}/{n_infer} inferences) ===")
    header = "  " + "  ".join([f"{n:>8s}" for n in labels])
    print(header)
    print("  mean: " + "  ".join([f"{v:8.3f}" for v in mean]))
    print("  std : " + "  ".join([f"{v:8.3f}" for v in std]))
    print("  argmax count: " +
          "  ".join([f"{n}={c}/{all_probs.shape[0]}"
                     for n, c in zip(labels, argmax_counts)]))
    return all_probs


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--agent", required=True,
                   help="path to robomimic .pth DP checkpoint")
    p.add_argument("--classifier", default=None,
                   help="path to mode classifier .pth "
                        "(mc_classifier_3way_best.pth or bin_classifier_2way_best.pth)")
    p.add_argument("--seed", type=int, default=None,
                   help="seed for torch+numpy AND for the perturbation RNG. "
                        "Fixing this makes a session fully reproducible.")

    # Robot
    p.add_argument("--zmq-host", default="localhost")
    p.add_argument("--zmq-port", type=int, default=5555)
    p.add_argument("--step-duration", type=float, default=0.6,
                   help="forwarded to FR3RobotEnv.step_duration")
    p.add_argument("--use-impedance", action="store_true")
    p.add_argument("--speed-factor", type=float, default=0.25,
                   help="speed_factor for move_to_joints (smaller = slower).")
    p.add_argument("--settle-s", type=float, default=1.0,
                   help="seconds to wait after each move_to_joints before "
                        "reading obs / joints (default: 1.0)")

    # Inference
    p.add_argument("--n-infer", type=int, default=10,
                   help="number of diffusion inferences per trial (default: 10)")
    p.add_argument("--est-total-steps", type=int, default=80,
                   help="denominator for the classifier's progress feature")

    return p


def main():
    args = build_parser().parse_args()

    # 1) Policy
    policy, ckpt_dict, config = load_policy(args.agent, seed=args.seed)
    patch_policy_chunk_capture(policy)
    print("\n[policy] expected obs:")
    for k, shape in ckpt_dict["shape_metadata"]["all_shapes"].items():
        print(f"   {k:30s} {tuple(shape)}")

    # 2) Classifier (optional)
    mode_logger = None
    if args.classifier is not None:
        if "action_normalization_stats" not in ckpt_dict:
            raise RuntimeError(
                "DP checkpoint missing 'action_normalization_stats'; the "
                "classifier needs these to denormalize the action chunk."
            )
        clf_device = str(getattr(policy.policy, "device", "cuda"))
        mode_logger = ModeLogger(
            classifier_ckpt_path=args.classifier,
            ckpt_dict=ckpt_dict,
            device=clf_device,
        )
    else:
        print("[warn] no --classifier given; trials will run inferences but "
              "won't print P(class).")

    # 3) Env + cameras
    print(f"\n[env] initializing FR3EvalEnv (ZMQ {args.zmq_host}:{args.zmq_port}) ...")
    env = FR3EvalEnv(
        ckpt_dict=ckpt_dict,
        config=config,
        zmq_host=args.zmq_host,
        zmq_port=args.zmq_port,
        step_duration=args.step_duration,
        use_impedance=args.use_impedance,
    )
    producer = FrameProducer(
        env.realsense_pipeline, env.realsense_align,
        env.oak_pipeline, getattr(env, "oak_output", None),
    )
    if env.realsense_pipeline is not None or env.oak_pipeline is not None:
        producer.start()
        env.attach_producer(producer)

    # 4) Reset to home and record the home joint vector. env.start_eef_joint_pos
    #    is the configured home; we also confirm against the robot's actual
    #    reading so the user sees any servo offset.
    rng = np.random.default_rng(args.seed)
    try:
        print("\n[init] env.reset() — moving to home ...")
        env.reset()
        time.sleep(args.settle_s)
        home_cfg = np.asarray(env.start_eef_joint_pos, dtype=float)
        home_actual = np.asarray(env.robot.get_joint_positions(), dtype=float)
        print("[init] home (config) : " +
              ", ".join(f"{j:+.4f}" for j in home_cfg))
        print("[init] home (actual) : " +
              ", ".join(f"{j:+.4f}" for j in home_actual))
        print("[init] config-vs-actual delta (deg): " +
              ", ".join(f"{d:+.3f}"
                        for d in np.rad2deg(home_actual - home_cfg)))
        # Use the actual reading as the base for noise — that's what the
        # robot is sitting at right now.
        home = home_actual.copy()

        # --- main perturbation loop ---
        while True:
            max_deg, label = prompt_noise_magnitude()
            if label == "quit":
                break
            if max_deg is None:
                continue
            print(f"\n>>> Trial: {label} <<<")
            run_trial(
                policy=policy,
                env=env,
                mode_logger=mode_logger,
                home_joints=home,
                max_deg=max_deg,
                n_infer=args.n_infer,
                est_total_steps=args.est_total_steps,
                rng=rng,
                settle_s=args.settle_s,
                speed_factor=args.speed_factor,
            )
            # Return to home for a clean next trial.
            print("\n[reset] returning to home ...")
            try:
                env.robot.move_to_joints(home, speed_factor=args.speed_factor)
                time.sleep(args.settle_s)
            except Exception as e:
                print(f"[reset] move_to_joints(home) failed: {e}; trying env.reset()")
                try:
                    env.reset()
                    time.sleep(args.settle_s)
                except Exception as e2:
                    print(f"[reset] env.reset() also failed: {e2} — exiting.")
                    break

    except KeyboardInterrupt:
        print("\nCtrl-C — exiting.")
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


if __name__ == "__main__":
    main()
