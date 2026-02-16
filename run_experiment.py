# run_experiment.py
# Headless eval + HC/T+H smoother flags + action-mode + neutral/matched eval
# ✅ NEW: ASAP-PPO args (lam_p, lam_s, lam_t, use_asap)

from envs.wrappers import ActionSmoothingWrapper     # detached smoother wrapper

from pathlib import Path
import sys
import argparse
import ray
from functools import partial

import numpy as np
import torch
import pickle
import shutil
import os

from rl.algos.ppo import PPO
from rl.envs.wrappers import SymmetricEnv            # repo wrapper
from utils.action_smoother import HCSmoother         # HC/T+H smoother


def import_env(env_name_str):
    if env_name_str == 'jvrc_walk':
        from envs.jvrc import JvrcWalkEnv as Env
    elif env_name_str == 'jvrc_step':
        from envs.jvrc import JvrcStepEnv as Env
    elif env_name_str == 'h1':
        from envs.h1 import H1Env as Env
    else:
        raise Exception("Check env name!")
    return Env


def run_experiment(args):
    # import the correct environment
    Env = import_env(args.env)

    # base env factory
    env_fn = partial(Env, path_to_yaml=args.yaml)

    # probe once (for symmetry metadata)
    _env = env_fn()
    if not args.no_mirror:
        try:
            print("Wrapping in SymmetricEnv.")
            env_fn = partial(
                SymmetricEnv, env_fn,
                mirrored_obs=_env.robot.mirrored_obs,
                mirrored_act=_env.robot.mirrored_acts,
                clock_inds=_env.robot.clock_inds
            )
        except AttributeError as e:
            print("Warning! Cannot use SymmetricEnv.", e)
    _env.close()

    # ---- HC/T+H smoothing wrapper (Option A: detached) ----
    def make_env_with_mode():
        env = env_fn()
        if args.action_mode == "detached":
            if args.smooth == "hc":
                act_dim = int(env.action_space.shape[0])
                smoother = HCSmoother(
                    action_dim=act_dim,
                    W=args.smooth_w,
                    p=2,
                    gamma=args.smooth_gamma,
                    delta=args.smooth_delta,
                    rho=args.smooth_cap_rho,
                    cap_c=args.smooth_cap_c,
                    adaptive=(not args.smooth_no_adapt),
                    eta=args.smooth_eta,
                    sigma2=args.smooth_sigma2,
                    ema_alpha=args.smooth_ema_alpha,
                )
                env = ActionSmoothingWrapper(env, smoother)
        return env
    # -------------------------------------------------------

    # Parallelism
    if not ray.is_initialized():
        ray.init(num_cpus=args.num_procs)

    # dump hyperparameters
    Path.mkdir(args.logdir, parents=True, exist_ok=True)
    pkl_path = Path(args.logdir, "experiment.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump(args, f)

    # copy config file
    if args.yaml:
        config_out_path = Path(args.logdir, "config.yaml")
        shutil.copyfile(args.yaml, config_out_path)

    algo = PPO(make_env_with_mode, args)
    algo.train(make_env_with_mode, args.n_itr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python run_experiment.py [train|eval] ...")

    if sys.argv[1] == 'train':
        sys.argv.remove(sys.argv[1])

        # --- original args (unchanged) ---
        parser.add_argument("--env", required=True, type=str)
        parser.add_argument("--logdir", default=Path("/tmp/logs"), type=Path)
        parser.add_argument("--input-norm-steps", type=int, default=100000)
        parser.add_argument("--n-itr", type=int, default=20000)
        parser.add_argument("--lr", type=float, default=1e-4)
        parser.add_argument("--eps", type=float, default=1e-5)
        parser.add_argument("--lam", type=float, default=0.95)
        parser.add_argument("--gamma", type=float, default=0.99)
        parser.add_argument("--std-dev", type=float, default=0.223)
        parser.add_argument("--learn-std", action="store_true")
        parser.add_argument("--entropy-coeff", type=float, default=0.0)
        parser.add_argument("--clip", type=float, default=0.2)
        parser.add_argument("--minibatch-size", type=int, default=64)
        parser.add_argument("--epochs", type=int, default=3)
        parser.add_argument("--use-gae", type=bool, default=True)
        parser.add_argument("--num-procs", type=int, default=12)
        parser.add_argument("--max-grad-norm", type=float, default=0.05)
        parser.add_argument("--max-traj-len", type=int, default=400)
        parser.add_argument("--no-mirror", action="store_true")
        parser.add_argument("--mirror-coeff", type=float, default=0.4)
        parser.add_argument("--eval-freq", type=int, default=100)
        parser.add_argument("--continued", type=Path, help="path to pretrained weights")
        parser.add_argument("--recurrent", action="store_true")
        parser.add_argument("--imitate", type=str, default=None)
        parser.add_argument("--imitate-coeff", type=float, default=0.3)
        parser.add_argument("--yaml", type=str, default=None)

        # --- NEW: integration mode (training) ---
        parser.add_argument("--action-mode", type=str, default="none",
                            choices=["none", "detached", "layer", "reg", "layer+reg"],
                            help="Choose integration: detached smoother; learnable layer; "
                                 "smoothness regularizer; or both layer+reg.")

        # --- NEW: regularizer & layer options (forwarded to PPO/actor if used) ---
        parser.add_argument("--reg-lambda", type=float, default=0.0,
                            help="λ for jerk/roughness regularizer (reg/layer+reg)")
        parser.add_argument("--layer-bias", action="store_true",
                            help="Use bias in linear action bijector (layer/layer+reg)")

        # --- Smoother flags (used when action-mode=detached) ---
        parser.add_argument("--smooth", type=str, default="none",
                            choices=["none", "hc"], help="Action smoother (detached mode)")
        parser.add_argument("--smooth-w", dest="smooth_w", type=int, default=32)
        parser.add_argument("--smooth-gamma", dest="smooth_gamma", type=float, default=0.18)
        parser.add_argument("--smooth-delta", dest="smooth_delta", type=float, default=0.02)
        parser.add_argument("--smooth-eta", dest="smooth_eta", type=float, default=0.6)
        parser.add_argument("--smooth-sigma2", dest="smooth_sigma2", type=float, default=1e-2)
        parser.add_argument("--smooth-cap-rho", dest="smooth_cap_rho", type=float, default=0.25)
        parser.add_argument("--smooth-cap-c", dest="smooth_cap_c", type=float, default=0.85)
        parser.add_argument("--smooth-no-adapt", dest="smooth_no_adapt", action="store_true",
                            help="Disable Wiener-like adaptive blend")
        parser.add_argument("--smooth-ema-alpha", dest="smooth_ema_alpha", type=float, default=0.9)

        # --- NEW: layer-mode HC operator flags ---
        parser.add_argument("--layer-hc", action="store_true",
                            help="Enable HC even-conv smoothing inside layer mode (post-bijector).")
        parser.add_argument("--layer-hc-M", type=int, default=0,
                            help="Half-window size M (total length=2M+1). Use 0 to disable.")
        parser.add_argument("--layer-hc-h", type=float, default=1.0,
                            help="Control step h used in the HC formula, e.g., 0.005 for 200 Hz.")
        parser.add_argument("--layer-hc-learnable", action="store_true",
                            help="Make HC taps learnable (f[0..M]).")

        # ✅ NEW: ASAP-PPO toggles & weights (default OFF so nothing changes unless you enable it)
        parser.add_argument("--use-asap", action="store_true", default=False,
                            help="Enable ASAP-PPO (policy smoothness via prediction/acc/jerk penalties).")
        parser.add_argument("--lam-p", type=float, default=2.0,
                            help="ASAP λ_p (prediction loss weight).")
        parser.add_argument("--lam-s", type=float, default=0.3,
                            help="ASAP λ_s (smoothness/acceleration weight).")
        parser.add_argument("--lam-t", type=float, default=0.05,
                            help="ASAP λ_t (temporal/jerk weight).")

        args = parser.parse_args()
        run_experiment(args)

    elif sys.argv[1] == 'eval':
        sys.argv.remove(sys.argv[1])

        parser.add_argument("--path", type=Path, default=Path("/tmp/logs"),
                            help="Path to trained model dir or actor.pt")
        parser.add_argument("--out-dir", type=Path, default=None,
                            help="Directory to save optional videos")
        parser.add_argument("--ep-len", type=int, default=10,
                            help="Episode length to play (in seconds)")

        # NEW: choose env for eval (neutral vs matched)
        parser.add_argument("--replay-env", type=str, default="matched",
                            choices=["matched", "neutral"],
                            help="'matched' recreates train-time env wrappers; "
                                 "'neutral' forces a plain env (no detached smoothing).")

        # NEW: action-mode resolver for eval
        parser.add_argument("--action-mode", type=str, default="auto",
                            choices=["auto", "none", "detached", "layer", "reg", "layer+reg"],
                            help="'auto' = use train-time mode from experiment.pkl. "
                                 "Override to force a mode at eval.")

        # If we want 'detached' at eval, decide where to get smoother params
        parser.add_argument("--use_train_smoother", action="store_true", default=True,
                            help="When replay-env=matched and mode=detached, use smoother "
                                 "hyperparams stored in experiment.pkl (recommended).")

        # Detached smoother flags (used only if we force detached & not using train params)
        parser.add_argument("--smooth", type=str, default="hc", choices=["hc"])
        parser.add_argument("--smooth-w", dest="smooth_w", type=int, default=32)
        parser.add_argument("--smooth-gamma", dest="smooth_gamma", type=float, default=0.18)
        parser.add_argument("--smooth-delta", dest="smooth_delta", type=float, default=0.02)
        parser.add_argument("--smooth-eta", dest="smooth_eta", type=float, default=0.6)
        parser.add_argument("--smooth-sigma2", dest="smooth_sigma2", type=float, default=1e-2)
        parser.add_argument("--smooth-cap-rho", dest="smooth_cap_rho", type=float, default=0.25)
        parser.add_argument("--smooth-cap-c", dest="smooth_cap_c", type=float, default=0.85)
        parser.add_argument("--smooth-no-adapt", dest="smooth_no_adapt", action="store_true")
        parser.add_argument("--smooth-ema-alpha", dest="smooth_ema_alpha", type=float, default=0.9)

        # Headless / video flags
        parser.add_argument("--headless", action="store_true", default=True,
                            help="Force headless (sets MUJOCO_GL=egl if unset).")
        parser.add_argument("--save-video", action="store_true", default=False,
                            help="If set, save offscreen MP4 (no viewer).")
        parser.add_argument("--video-h", type=int, default=480)
        parser.add_argument("--video-w", type=int, default=640)

        args = parser.parse_args()

        # Set headless backend before any Mujoco-based env is constructed
        if args.headless and "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"  # or 'osmesa' for CPU-only

        # Load artifacts
        if args.path.is_file() and args.path.suffix == ".pt":
            path_to_actor = args.path
        elif args.path.is_dir():
            path_to_actor = Path(args.path, "actor.pt")
        else:
            raise Exception("Invalid path to actor module: ", args.path)

        path_to_critic = Path(path_to_actor.parent, "critic" + str(path_to_actor).split('actor')[1])
        path_to_pkl = Path(path_to_actor.parent, "experiment.pkl")

        # load experiment args (for env name & train-time settings)
        run_args = pickle.load(open(path_to_pkl, "rb"))

        # import the correct environment
        Env = import_env(run_args.env)
        yaml_path = Path(run_args.yaml) if (hasattr(run_args, "yaml") and run_args.yaml is not None) else None

        # Decide eval action mode
        eval_mode = args.action_mode
        if eval_mode == "auto":
            eval_mode = getattr(run_args, "action_mode", "none")
        if args.replay_env == "neutral":
            eval_mode = "none"  # force plain env for fair comparison

        # Build base env
        base_fn = partial(Env, path_to_yaml=yaml_path)
        _probe = base_fn()
        if not getattr(run_args, "no_mirror", False):
            try:
                base_fn = partial(
                    SymmetricEnv, base_fn,
                    mirrored_obs=_probe.robot.mirrored_obs,
                    mirrored_act=_probe.robot.mirrored_acts,
                    clock_inds=_probe.robot.clock_inds
                )
            except AttributeError:
                pass
        _probe.close()

        def make_env():
            env = base_fn()
            if eval_mode == "detached":
                # Resolve smoother hyperparams
                if args.use_train_smoother:
                    smooth_kind = getattr(run_args, "smooth", "hc")
                    W      = getattr(run_args, "smooth_w", args.smooth_w)
                    gamma  = getattr(run_args, "smooth_gamma", args.smooth_gamma)
                    delta  = getattr(run_args, "smooth_delta", args.smooth_delta)
                    eta    = getattr(run_args, "smooth_eta", args.smooth_eta)
                    sigma2 = getattr(run_args, "smooth_sigma2", args.smooth_sigma2)
                    rho    = getattr(run_args, "smooth_cap_rho", args.smooth_cap_rho)
                    cap_c  = getattr(run_args, "smooth_cap_c", args.smooth_cap_c)
                    no_adapt = getattr(run_args, "smooth_no_adapt", False)
                    ema_a  = getattr(run_args, "smooth_ema_alpha", args.smooth_ema_alpha)
                else:
                    smooth_kind = args.smooth
                    W, gamma, delta = args.smooth_w, args.smooth_gamma, args.smooth_delta
                    eta, sigma2 = args.smooth_eta, args.smooth_sigma2
                    rho, cap_c = args.smooth_cap_rho, args.smooth_cap_c
                    no_adapt, ema_a = args.smooth_no_adapt, args.smooth_ema_alpha

                print(f"[eval] mode=detached (matched). smoother={smooth_kind} W={W} "
                      f"gamma={gamma} delta={delta} adaptive={not no_adapt}")

                if smooth_kind == "hc":
                    act_dim = int(env.action_space.shape[0])
                    smoother = HCSmoother(
                        action_dim=act_dim,
                        W=W, p=2, gamma=gamma, delta=delta,
                        rho=rho, cap_c=cap_c,
                        adaptive=(not no_adapt), eta=eta, sigma2=sigma2, ema_alpha=ema_a,
                    )
                    env = ActionSmoothingWrapper(env, smoother)
            else:
                print(f"[eval] mode={eval_mode} (no detached env wrapper).")
            return env

        env = make_env()

        # Load policy
        policy = torch.load(path_to_actor, weights_only=False)
        critic = torch.load(path_to_critic, weights_only=False)
        policy.eval()
        critic.eval()

        # Headless evaluator expected at rl.utils.eval
        from rl.utils.eval import EvaluateEnv
        args.path = path_to_actor   # for video naming
        e = EvaluateEnv(env, policy, args)
        e.run()

    else:
        raise SystemExit("First argument must be 'train' or 'eval'.")
