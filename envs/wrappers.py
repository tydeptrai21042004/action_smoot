# envs/wrappers.py
# envs/wrappers.py (append)
from __future__ import annotations
import gym
import numpy as np

from typing import Any
import numpy as np
class ActionRepeatWrapper(gym.Wrapper):
    """
    Repeat each action for R env steps. Returns the last obs and the sum of rewards.
    Terminates early if env is done.
    """
    def __init__(self, env, repeat: int = 2):
        super().__init__(env)
        assert repeat >= 1
        self.repeat = int(repeat)

    def step(self, action):
        total_reward = 0.0
        done = False
        info = {}
        obs = None
        for i in range(self.repeat):
            obs, r, terminated, truncated, info = self.env.step(action) \
                if hasattr(self.env, "np_random") and len(self.env.step(action)) == 5 \
                else (*self.env.step(action), {})  # gym vs gymnasium
            total_reward += float(r)
            done = (terminated if 'terminated' in info else False) or (truncated if 'truncated' in info else False)
            # Best-effort support for Gym Classic API:
            if len((obs, r, done, info)) == 4 and isinstance(done, (bool, np.bool_)):
                if done:
                    break
            else:
                if terminated or truncated:
                    break
        # Try to emit Gymnasium 5-tuple when possible
        try:
            return obs, total_reward, terminated, truncated, info
        except Exception:
            return obs, total_reward, done, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

# New (safe to add; this file name doesn't collide with rl.envs.wrappers)



class ActionSmoothingWrapper:
    """
    Detached post-processing: PPO samples a_raw; we pass S(a_raw) to env.
    No gradients flow through this wrapper.
    """
    def __init__(self, env, smoother):
        self.env = env
        self.smoother = smoother

    def reset(self, *args, **kwargs):
        if hasattr(self.smoother, "reset"):
            self.smoother.reset()
        return self.env.reset(*args, **kwargs)

    def step(self, a_raw):
        a_env = self.smoother(a_raw)
        return self.env.step(a_env)

    # proxy everything else
    def __getattr__(self, name):
        return getattr(self.env, name)
