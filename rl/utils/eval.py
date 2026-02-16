# rl/utils/eval.py  (HEADLESS + optional offscreen MP4)
import os
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

# ---- Optional: offscreen video (only imported if requested) ----
def _lazy_mujoco_renderer(model, height, width):
    import mujoco  # imported only when needed
    return mujoco.Renderer(model, height=height, width=width)

def _default_outdir(args):
    return Path(args.path.parent, "videos") if getattr(args, "path", None) else Path("./videos")

def _env_dt(env, fallback_hz=200):
    # Try MuJoCo attributes, then generic, else fallback
    try:
        # MuJoCo-style
        fs = getattr(env, "frame_skip", 1)
        dt = float(env.model.opt.timestep) * float(fs)
        if dt > 0:
            return dt
    except Exception:
        pass
    for cand in ("dt", "control_timestep", "time_step"):
        if hasattr(env, cand) and float(getattr(env, cand)) > 0:
            return float(getattr(env, cand))
    return 1.0 / float(fallback_hz)

def _jerk_metric(actions, ctrl_hz):
    # actions: (T, D)
    diffs = np.abs(np.diff(actions, axis=0))
    return float(diffs.mean() * ctrl_hz)

def _hf_ratio(actions, ctrl_hz, fc_hz=6.0):
    # Welch PSD per joint, ratio of power >= fc to total
    from scipy.signal import welch  # SciPy Welch PSD estimator
    T, D = actions.shape
    ratios = []
    for j in range(D):
        f, Pxx = welch(actions[:, j], fs=ctrl_hz, window="hann",
                       nperseg=min(128, T if T > 0 else 128), noverlap=None)
        top = Pxx[f >= fc_hz].sum()
        tot = Pxx.sum() + 1e-12
        ratios.append(top / tot)
    return float(np.mean(ratios))

class EvaluateEnv:
    """
    Headless evaluator:
      - No mujoco.viewer, no onscreen rendering.
      - Optional offscreen MP4 via --save-video (uses mujoco.Renderer only).
      - Prints return, jerk, HF_ratio.
    """
    def __init__(self, env, policy, args):
        self.env = env
        self.policy = policy
        self.ep_sec = float(args.ep_len)  # ep_len is in seconds in your CLI
        self.save_video = getattr(args, "save_video", False)
        self.video_h = getattr(args, "video_h", 480)
        self.video_w = getattr(args, "video_w", 640)

        # Prepare optional video writer
        self.writer = None
        if self.save_video:
            try:
                import imageio
                out_dir = getattr(args, "out_dir", None) or _default_outdir(args)
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                now = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
                stem = Path(args.path).stem if getattr(args, "path", None) else "eval"
                self.video_path = Path(out_dir, f"{stem}-{now}.mp4")
                self.imageio = imageio
            except Exception as e:
                print("[warn] Could not init video writer:", e)
                self.save_video = False

        # lazily create offscreen renderer on first use
        self._renderer = None

    @torch.no_grad()
    def run(self):
        # Determine dt and control rate
        dt = _env_dt(self.env)
        ctrl_hz = 1.0 / dt
        T = max(1, int(self.ep_sec / dt))

        # Init episode
        out = self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        ret = 0.0
        actions = []

        if self.save_video:
            # lazy init renderer after reset (need self.env.model)
            try:
                self._renderer = _lazy_mujoco_renderer(self.env.model, self.video_h, self.video_w)
                self.writer = self.imageio.get_writer(self.video_path, fps=int(min(60, ctrl_hz)))
            except Exception as e:
                print("[warn] Offscreen renderer disabled:", e)
                self.save_video = False

        for t in range(T):
            # policy forward (supports deterministic or mean output)
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            out = self.policy(obs_t)
            if isinstance(out, (tuple, list)) and len(out) >= 1:
                # Common PPO: returns (mu, sigma)
                mu = out[0]
                a_raw = mu.squeeze(0).cpu().numpy()
            else:
                a_raw = out.squeeze(0).cpu().numpy()
            actions.append(a_raw)

            step_out = self.env.step(a_raw.copy())
            # Support old Gym API (obs, reward, done, info) and Gymnasium API (obs, reward, terminated, truncated, info)
            if len(step_out) == 4:
                obs, r, done, _ = step_out
                terminated, truncated = done, False
            else:
                obs, r, terminated, truncated, _ = step_out
            ret += float(r)
            if terminated or truncated:
                break

            # Optional offscreen frame
            if self.save_video and self._renderer is not None:
                try:
                    self._renderer.update_scene(self.env.data)
                    frame = self._renderer.render()
                    self.writer.append_data(frame)
                except Exception as e:
                    print("[warn] video frame skipped:", e)
                    self.save_video = False

        actions = np.asarray(actions, dtype=np.float32)
        jerk = _jerk_metric(actions, ctrl_hz) if actions.shape[0] > 1 else 0.0
        hf = _hf_ratio(actions, ctrl_hz, fc_hz=6.0) if actions.shape[0] > 16 else 0.0

        print(f"[eval] return={ret:.3f}  jerk={jerk:.5f}  HF_ratio={hf:.5f}  (ctrl_hz≈{ctrl_hz:.1f})")

        # Close writer if used
        if self.writer is not None:
            try:
                self.writer.close()
                print(f"[eval] saved video: {self.video_path}")
            except Exception:
                pass

        try:
            self.env.close()
        except Exception:
            pass
