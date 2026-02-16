from typing import Tuple
import torch
import torch.nn as nn

from rl.components.linear_action_layer import LinearBijector, HCEvenFIRCausal


class ActorWithLinearTransform(nn.Module):
    """
    Wraps a base Gaussian actor. Keeps the distribution over RAW actions.
    For env execution, applies an invertible linear map (bijector) and
    optional streaming HC even-convolution in layer mode.

    - policy.distribution(obs) -> distribution over RAW actions (unchanged).
    - policy.act_and_env(obs, deterministic=False) -> (raw_action, env_action).
    - policy(obs, deterministic=False) -> ENV action (used by eval / mirror loss).
    - Proxies needed attributes for PPO: state_dim, action_dim, stds, obs_mean/std.
    - Proxies ASAP API: enable_asap(), predict_next_action().
    """
    def __init__(self,
                 base_policy: nn.Module,
                 action_dim: int,
                 bias: bool = False,
                 layer_hc: bool = False,
                 layer_hc_M: int = 0,
                 layer_hc_h: float = 1.0,
                 layer_hc_learnable: bool = False):
        super().__init__()
        self.base = base_policy
        self.action_dim = int(action_dim)
        self.state_dim = getattr(base_policy, "state_dim", None)

        self.bij = LinearBijector(self.action_dim, init_identity=True, bias=bias)

        self.layer_hc = bool(layer_hc and layer_hc_M > 0)
        if self.layer_hc:
            self.hc = HCEvenFIRCausal(
                self.action_dim,
                M=int(layer_hc_M),
                h=float(layer_hc_h),
                num_envs=1,
                learnable=bool(layer_hc_learnable),
            )
        else:
            self.hc = None

    # ---------- Proxy common attributes used in PPO ----------
    @property
    def stds(self):
        return self.base.stds

    @stds.setter
    def stds(self, v):
        self.base.stds = v

    @property
    def obs_mean(self):
        return self.base.obs_mean

    @obs_mean.setter
    def obs_mean(self, v):
        self.base.obs_mean = v

    @property
    def obs_std(self):
        return self.base.obs_std

    @obs_std.setter
    def obs_std(self, v):
        self.base.obs_std = v

    # ---------- Distribution over RAW actions ----------
    def distribution(self, obs: torch.Tensor):
        return self.base.distribution(obs)

    # ---------- ASAP proxies ----------
    def enable_asap(self, *args, **kwargs):
        """
        Initialize ASAP heads inside the base actor.
        PPO must call this once before using predict_next_action().
        """
        if not hasattr(self.base, "enable_asap"):
            raise RuntimeError("Base policy has no enable_asap(). You are using --use-asap with a non-ASAP actor.")
        return self.base.enable_asap(*args, **kwargs)

    def predict_next_action(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Predict next RAW action using base ASAP head, then map to ENV space via bijector.
        (No streaming HC here because minibatches have no temporal order.)
        """
        if not hasattr(self.base, "predict_next_action"):
            raise RuntimeError("Base policy has no predict_next_action().")
        raw_next = self.base.predict_next_action(obs)
        return self.bij(raw_next)

    # ---------- Sampling-time API ----------
    @torch.no_grad()
    def act_and_env(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        pdf = self.base.distribution(obs.unsqueeze(0))  # (1, D)
        raw = pdf.mean[0] if deterministic else pdf.sample()[0]
        env_a = self.bij(raw)
        if self.hc is not None:
            env_a = self.hc.forward_step(env_a.unsqueeze(0)).squeeze(0)
        return raw, env_a

    def forward(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        raw = self.base(obs, deterministic=True) if deterministic else self.base(obs, deterministic=False)
        return self.bij(raw)

    @torch.no_grad()
    def reset_filter(self):
        if self.hc is not None:
            self.hc.reset()
