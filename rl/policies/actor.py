# rl/policies/actor.py
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.policies.base import Net


class Actor(Net):
    def __init__(self):
        super(Actor, self).__init__()

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Linear_Actor(Actor):
    def __init__(self, state_dim, action_dim, hidden_size=32):
        super(Linear_Actor, self).__init__()

        self.l1 = nn.Linear(state_dim, hidden_size)
        self.l2 = nn.Linear(hidden_size, action_dim)

        self.action_dim = action_dim

        for p in self.parameters():
            p.data = torch.zeros_like(p.data)

    def forward(self, state):
        a = self.l1(state)
        a = self.l2(a)
        return a


class FF_Actor(Actor):
    def __init__(self, state_dim, action_dim, layers=(256, 256), nonlinearity=F.relu):
        super(FF_Actor, self).__init__()

        self.actor_layers = nn.ModuleList()
        self.actor_layers += [nn.Linear(state_dim, layers[0])]
        for i in range(len(layers) - 1):
            self.actor_layers += [nn.Linear(layers[i], layers[i + 1])]
        self.network_out = nn.Linear(layers[-1], action_dim)

        self.action_dim = action_dim
        self.nonlinearity = nonlinearity

        self.initialize_parameters()

    def forward(self, state, deterministic=True):
        x = state
        for layer in self.actor_layers:
            x = self.nonlinearity(layer(x))
        action = torch.tanh(self.network_out(x))
        return action


class LSTM_Actor(Actor):
    """
    Deterministic LSTM actor (kept for compatibility).
    NOTE: fixed two bugs:
      - network_out input dim
      - double-application of network_out in forward
    """
    def __init__(self, state_dim, action_dim, layers=(128, 128), nonlinearity=torch.tanh):
        super(LSTM_Actor, self).__init__()

        self.actor_layers = nn.ModuleList()
        self.actor_layers += [nn.LSTMCell(state_dim, layers[0])]
        for i in range(len(layers) - 1):
            self.actor_layers += [nn.LSTMCell(layers[i], layers[i + 1])]

        self.network_out = nn.Linear(layers[-1], action_dim)  # FIX
        self.action_dim = action_dim
        self.nonlinearity = nonlinearity

        self.init_hidden_state()

    def get_hidden_state(self):
        return self.hidden, self.cells

    def set_hidden_state(self, data):
        if len(data) != 2:
            raise ValueError("Got invalid hidden state data.")
        self.hidden, self.cells = data

    def init_hidden_state(self, batch_size=1):
        device = next(self.parameters()).device
        self.hidden = [torch.zeros(batch_size, l.hidden_size, device=device) for l in self.actor_layers]
        self.cells = [torch.zeros(batch_size, l.hidden_size, device=device) for l in self.actor_layers]

    def forward(self, x, deterministic=True):
        dims = len(x.size())

        if dims == 3:  # (T, B, obs)
            self.init_hidden_state(batch_size=x.size(1))
            y = []
            for x_t in x:
                for idx, layer in enumerate(self.actor_layers):
                    h, c = self.hidden[idx], self.cells[idx]
                    self.hidden[idx], self.cells[idx] = layer(x_t, (h, c))
                    x_t = self.hidden[idx]
                y.append(x_t)
            x = torch.stack(y, dim=0)  # (T, B, H)
            action = self.network_out(x)
            return action

        # dims == 1 or 2
        if dims == 1:
            x = x.view(1, -1)

        for idx, layer in enumerate(self.actor_layers):
            h, c = self.hidden[idx], self.cells[idx]
            self.hidden[idx], self.cells[idx] = layer(x, (h, c))
            x = self.hidden[idx]

        if dims == 1:
            x = x.view(-1)

        action = self.network_out(x)  # FIX: apply once
        return action


class Gaussian_FF_Actor(Actor):
    """
    Gaussian MLP actor used by PPO.

    Minimal additions for ASAP-PPO integration:
      - optional, LAZY creation of next-action predictor head + frozen target head
      - helper methods: get_pure_action(), predict_next_action(), predict_next_action_target()
      - polyak_update_targets()

    These additions do NOT affect normal PPO unless you call enable_asap().
    """
    def __init__(
        self,
        state_dim,
        action_dim,
        layers=(256, 256),
        nonlinearity=torch.nn.functional.relu,
        init_std=0.2,
        learn_std=False,
        bounded=False,
        normc_init=True,
    ):
        super(Gaussian_FF_Actor, self).__init__()

        self.actor_layers = nn.ModuleList()
        self.actor_layers += [nn.Linear(state_dim, layers[0])]
        for i in range(len(layers) - 1):
            self.actor_layers += [nn.Linear(layers[i], layers[i + 1])]
        self.means = nn.Linear(layers[-1], action_dim)

        self.learn_std = learn_std
        if self.learn_std:
            self.stds = nn.Parameter(init_std * torch.ones(action_dim))
        else:
            self.stds = init_std * torch.ones(action_dim)

        self.action_dim = action_dim
        self.state_dim = state_dim
        self.nonlinearity = nonlinearity

        # Initialized to no input normalization, can be modified later
        self.obs_std = 1.0
        self.obs_mean = 0.0

        self.normc_init = normc_init
        self.bounded = bounded

        # ASAP heads are created lazily (compat with old checkpoints)
        # (When loading old pickles, these attrs may not exist; always use getattr.)
        self._asap_enabled = False
        self.next_action_net = None
        self.next_action_net_target = None

        self.init_parameters()

    def init_parameters(self):
        if self.normc_init:
            self.apply(normc_fn)
            self.means.weight.data.mul_(0.01)

    # ---------- shared feature extractor ----------
    def _extract_features(self, state: torch.Tensor) -> torch.Tensor:
        state = (state - self.obs_mean) / self.obs_std
        x = state
        for l in self.actor_layers:
            x = self.nonlinearity(l(x))
        return x

    def _get_dist_params(self, state):
        x = self._extract_features(state)
        mean = self.means(x)
        if self.bounded:
            mean = torch.tanh(mean)

        # Make std broadcastable to mean shape
        sd = self.stds
        if sd.ndim == 1 and mean.ndim >= 2:
            sd = sd.view(1, -1).expand_as(mean)
        return mean, sd

    def forward(self, state, deterministic=True):
        mu, sd = self._get_dist_params(state)
        if not deterministic:
            action = torch.distributions.Normal(mu, sd).sample()
        else:
            action = mu
        return action

    def distribution(self, inputs):
        mu, sd = self._get_dist_params(inputs)
        return torch.distributions.Normal(mu, sd)

    # ---------- ASAP helpers (optional) ----------
    def get_pure_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action (mean), kept as a named API for ASAP code."""
        return self.forward(obs, deterministic=True)

    def enable_asap(self):
        """
        Lazily create predictor + target predictor heads.
        Call this once at init time if you want ASAP losses.
        """
        if getattr(self, "_asap_enabled", False):
            return

        # infer latent dim from means input features
        latent_dim = self.means.in_features

        self.next_action_net = nn.Linear(latent_dim, self.action_dim)
        self.next_action_net_target = copy.deepcopy(self.next_action_net)
        for p in self.next_action_net_target.parameters():
            p.requires_grad = False

        self._asap_enabled = True

    def predict_next_action(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Predict next action from current obs (for ASAP 'predict_loss').
        Requires enable_asap().
        """
        if not getattr(self, "_asap_enabled", False) or self.next_action_net is None:
            raise RuntimeError("ASAP heads not initialized. Call policy.enable_asap() first.")
        feat = self._extract_features(obs)
        a = self.next_action_net(feat)
        if self.bounded:
            a = torch.tanh(a)
        return a

    @torch.no_grad()
    def predict_next_action_target(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Target predictor (Polyak-averaged) for stable training.
        Requires enable_asap().
        """
        if not getattr(self, "_asap_enabled", False) or self.next_action_net_target is None:
            raise RuntimeError("ASAP target head not initialized. Call policy.enable_asap() first.")
        feat = self._extract_features(obs)
        a = self.next_action_net_target(feat)
        if self.bounded:
            a = torch.tanh(a)
        return a

    @torch.no_grad()
    def polyak_update_targets(self, tau: float):
        """
        θ_target ← (1−τ) θ_target + τ θ
        Updates ONLY the ASAP target head.
        """
        if not getattr(self, "_asap_enabled", False) or self.next_action_net_target is None:
            return
        for p, p_targ in zip(self.next_action_net.parameters(), self.next_action_net_target.parameters()):
            p_targ.data.mul_(1.0 - tau)
            p_targ.data.add_(tau * p.data)


class Gaussian_LSTM_Actor(Actor):
    """
    Gaussian LSTM actor (kept for compatibility).
    NOTE: fixed network_out init to support layers length == 1 and avoid undefined i.
    """
    def __init__(
        self,
        state_dim,
        action_dim,
        layers=(128, 128),
        nonlinearity=F.tanh,
        normc_init=False,
        init_std=0.2,
        learn_std=False,
    ):
        super(Gaussian_LSTM_Actor, self).__init__()

        self.actor_layers = nn.ModuleList()
        self.actor_layers += [nn.LSTMCell(state_dim, layers[0])]
        for i in range(len(layers) - 1):
            self.actor_layers += [nn.LSTMCell(layers[i], layers[i + 1])]

        self.network_out = nn.Linear(layers[-1], action_dim)  # FIX
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.nonlinearity = nonlinearity

        # Initialized to no input normalization, can be modified later
        self.obs_std = 1.0
        self.obs_mean = 0.0

        self.learn_std = learn_std
        if self.learn_std:
            self.stds = nn.Parameter(init_std * torch.ones(action_dim))
        else:
            self.stds = init_std * torch.ones(action_dim)

        if normc_init:
            self.initialize_parameters()

        self.init_hidden_state()
        self.act = self.forward

    def _get_dist_params(self, state):
        state = (state - self.obs_mean) / self.obs_std
        dims = len(state.size())

        x = state
        if dims == 3:  # (T, B, obs)
            self.init_hidden_state(batch_size=x.size(1))
            y = []
            for x_t in x:
                for idx, layer in enumerate(self.actor_layers):
                    h, c = self.hidden[idx], self.cells[idx]
                    self.hidden[idx], self.cells[idx] = layer(x_t, (h, c))
                    x_t = self.hidden[idx]
                y.append(x_t)
            x = torch.stack(y, dim=0)

        else:
            if dims == 1:
                x = x.view(1, -1)
            for idx, layer in enumerate(self.actor_layers):
                h, c = self.hidden[idx], self.cells[idx]
                self.hidden[idx], self.cells[idx] = layer(x, (h, c))
                x = self.hidden[idx]
            if dims == 1:
                x = x.view(-1)

        mu = self.network_out(x)
        sd = self.stds
        if sd.ndim == 1 and mu.ndim >= 2:
            sd = sd.view(1, -1).expand_as(mu)
        return mu, sd

    def init_hidden_state(self, batch_size=1):
        device = next(self.parameters()).device
        self.hidden = [torch.zeros(batch_size, l.hidden_size, device=device) for l in self.actor_layers]
        self.cells = [torch.zeros(batch_size, l.hidden_size, device=device) for l in self.actor_layers]

    def forward(self, state, deterministic=True):
        mu, sd = self._get_dist_params(state)
        if not deterministic:
            action = torch.distributions.Normal(mu, sd).sample()
        else:
            action = mu
        return action

    def distribution(self, inputs):
        mu, sd = self._get_dist_params(inputs)
        return torch.distributions.Normal(mu, sd)


# Initialization scheme for gaussian mlp (from PPO paper)
# NOTE: the fact that this has the same name as a parameter caused a NASTY bug
# apparently "if <function_name>" evaluates to True in python...
def normc_fn(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        m.weight.data.normal_(0, 1)
        m.weight.data *= 1 / torch.sqrt(m.weight.data.pow(2).sum(1, keepdim=True))
        if m.bias is not None:
            m.bias.data.fill_(0)
