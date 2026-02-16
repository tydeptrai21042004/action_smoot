"""
Proximal Policy Optimization (clip objective) with optional action smoothing modes
+ ASAP-PPO losses (lam_p, lam_s, lam_t) integrated in the minimal way.
"""
from copy import deepcopy
from pathlib import Path
import sys
import time
import datetime
from typing import Optional, Tuple

import numpy as np
import ray
import torch
import torch.optim as optim
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter

from rl.storage.rollout_storage import PPOBuffer
from rl.policies.actor import Gaussian_FF_Actor, Gaussian_LSTM_Actor
from rl.policies.critic import FF_V, LSTM_V
from rl.envs.normalize import get_normalization_params
from rl.components.policy_wrap import ActorWithLinearTransform  # learnable action layer


class PPO:
    def __init__(self, env_fn, args):
        # --- core PPO ---
        self.gamma          = args.gamma
        self.lam            = args.lam
        self.lr             = args.lr
        self.eps            = args.eps
        self.ent_coeff      = args.entropy_coeff
        self.clip           = args.clip
        self.minibatch_size = args.minibatch_size
        self.epochs         = args.epochs
        self.max_traj_len   = args.max_traj_len
        self.use_gae        = args.use_gae
        self.n_proc         = args.num_procs
        self.grad_clip      = args.max_grad_norm
        self.mirror_coeff   = args.mirror_coeff
        self.eval_freq      = args.eval_freq
        self.recurrent      = args.recurrent
        self.imitate_coeff  = args.imitate_coeff

        # --- action integration modes in your repo ---
        self.action_mode    = getattr(args, "action_mode", "none")
        self.reg_lambda     = float(getattr(args, "reg_lambda", 0.0))
        self.layer_bias     = bool(getattr(args, "layer_bias", False))

        # --- layer-mode HC flags (post-bijector) ---
        self.layer_hc           = bool(getattr(args, "layer_hc", False))
        self.layer_hc_M         = int(getattr(args, "layer_hc_M", 0))
        self.layer_hc_h         = float(getattr(args, "layer_hc_h", 1.0))
        self.layer_hc_learnable = bool(getattr(args, "layer_hc_learnable", False))

        # --- ASAP-PPO hyperparams ---
        self.use_asap = bool(getattr(args, "use_asap", False))  # <<< REQUIRED
        self.lam_p = float(getattr(args, "lam_p", 0.0))  # prediction loss
        self.lam_s = float(getattr(args, "lam_s", 0.0))  # smooth (policy follows predictor)
        self.lam_t = float(getattr(args, "lam_t", 0.0))  # temporal (2nd-derivative) regularizer
        self.asap_tau = float(getattr(args, "asap_tau", 0.005))  # Polyak for target predictor

        # ASAP is enabled if flag is set OR any lambda > 0
        self.asap_enabled = self.use_asap or (self.lam_p > 0.0) or (self.lam_s > 0.0) or (self.lam_t > 0.0)

        # batch_size depends on number of parallel envs
        self.batch_size = self.n_proc * self.max_traj_len

        self.total_steps = 0
        self.highest_reward = -np.inf
        self.iteration_count = 0

        # logging
        self.save_path = Path(args.logdir)
        Path.mkdir(self.save_path, parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.save_path, flush_secs=10)

        # build/load nets
        obs_dim = env_fn().observation_space.shape[0]
        action_dim = env_fn().action_space.shape[0]

        if args.continued:
            path_to_actor = args.continued
            path_to_critic = Path(args.continued.parent, "critic" + str(args.continued).split('actor')[1])
            policy = torch.load(path_to_actor, weights_only=False)
            critic = torch.load(path_to_critic, weights_only=False)
            # (re)init stds
            if args.learn_std:
                policy.stds = torch.nn.Parameter(args.std_dev * torch.ones(action_dim))
            else:
                policy.stds = args.std_dev * torch.ones(action_dim)
            print("Loaded (pre-trained) actor from: ", path_to_actor)
            print("Loaded (pre-trained) critic from: ", path_to_critic)
        else:
            if args.recurrent:
                policy = Gaussian_LSTM_Actor(
                    obs_dim, action_dim,
                    init_std=args.std_dev,
                    learn_std=args.learn_std
                )
                critic = LSTM_V(obs_dim)
            else:
                policy = Gaussian_FF_Actor(
                    obs_dim, action_dim,
                    init_std=args.std_dev,
                    learn_std=args.learn_std,
                    bounded=False
                )
                critic = FF_V(obs_dim)

            if hasattr(env_fn(), 'obs_mean') and hasattr(env_fn(), 'obs_std'):
                obs_mean, obs_std = env_fn().obs_mean, env_fn().obs_std
            else:
                obs_mean, obs_std = get_normalization_params(
                    iter=args.input_norm_steps,
                    noise_std=1,
                    policy=policy,
                    env_fn=env_fn,
                    procs=args.num_procs
                )

            with torch.no_grad():
                policy.obs_mean, policy.obs_std = map(torch.Tensor, (obs_mean, obs_std))
                critic.obs_mean = policy.obs_mean
                critic.obs_std = policy.obs_std

        base_policy = None
        if args.imitate:
            base_policy = torch.load(args.imitate, weights_only=False)

        # Wrap with learnable linear bijector (and optional HC) if requested
        if self.action_mode in ("layer", "layer+reg") and not isinstance(policy, ActorWithLinearTransform):
            policy = ActorWithLinearTransform(
                policy,
                action_dim,
                bias=self.layer_bias,
                layer_hc=self.layer_hc,
                layer_hc_M=self.layer_hc_M,
                layer_hc_h=self.layer_hc_h,
                layer_hc_learnable=self.layer_hc_learnable,
            )

        # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        # REQUIRED FIX: initialize ASAP heads ONCE before any training usage
        # (works for plain actor and wrapper actor)
        if self.asap_enabled:
            if hasattr(policy, "enable_asap"):
                policy.enable_asap()
            elif hasattr(policy, "base") and hasattr(policy.base, "enable_asap"):
                policy.base.enable_asap()
            else:
                raise RuntimeError("ASAP enabled but policy has no enable_asap().")
        # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

        # snapshot AFTER wrapping + ASAP init
        self.old_policy = deepcopy(policy)
        self.policy = policy
        self.critic = critic
        self.base_policy = base_policy

    # ----------------- helpers (ASAP-compatible) -----------------
    def _policy_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic policy action in *ENV space* (wrapper-safe)."""
        try:
            return self.policy(obs, deterministic=True)
        except TypeError:
            return self.policy(obs)

    def _predict_next_action_env(self, obs: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Predictor output in *ENV space*.
        - If policy is wrapped: use base predictor, then bijector to env space.
        - If not wrapped: use policy.predict_next_action if it exists.
        Returns None if predictor is not available.
        """
        pol = self.policy

        # wrapper path: base predictor -> bijector (no streaming HC in batch mode)
        if hasattr(pol, "base") and hasattr(pol.base, "predict_next_action") and hasattr(pol, "bij"):
            base = pol.base
            if obs.ndim == 3:
                T, B, D = obs.shape
                flat = obs.reshape(T * B, D)
                pred_raw = base.predict_next_action(flat)
                pred_raw = pred_raw.reshape(T, B, -1)
            else:
                pred_raw = base.predict_next_action(obs)
            return pol.bij(pred_raw)

        # non-wrapper path
        if hasattr(pol, "predict_next_action"):
            if obs.ndim == 3:
                T, B, D = obs.shape
                flat = obs.reshape(T * B, D)
                pred = pol.predict_next_action(flat)
                return pred.reshape(T, B, -1)
            return pol.predict_next_action(obs)

        return None

    def _init_asap_targets(self) -> None:
        """Initialize target predictor networks if provided by actor implementation."""
        pol = self.policy
        if hasattr(pol, "_init_target_network"):
            pol._init_target_network()
            return
        if hasattr(pol, "base") and hasattr(pol.base, "_init_target_network"):
            pol.base._init_target_network()

    def _polyak_asap_targets(self) -> None:
        """Polyak update target predictor nets if provided."""
        tau = self.asap_tau
        pol = self.policy
        if hasattr(pol, "_polyak_update_targets"):
            pol._polyak_update_targets(tau)
            return
        if hasattr(pol, "base") and hasattr(pol.base, "_polyak_update_targets"):
            pol.base._polyak_update_targets(tau)

    @staticmethod
    def _build_prev_next_from_trajidx(
        observations: torch.Tensor, traj_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build prev/next obs and masks using episode boundaries given by traj_idx.

        Returns:
            prev_obs: (N, obs_dim)
            next_obs: (N, obs_dim)
            mask_next: (N,1) 1 where next exists within same episode (for lam_p/lam_s)
            mask_t: (N,1) 1 where prev & next exist within same episode (for lam_t)
        """
        N = observations.shape[0]
        prev_obs = observations.clone()
        next_obs = observations.clone()
        mask_next = torch.zeros((N, 1), dtype=observations.dtype, device=observations.device)
        mask_t = torch.zeros((N, 1), dtype=observations.dtype, device=observations.device)

        idx = [int(x) for x in traj_idx.detach().cpu().tolist()]
        for s, e in zip(idx[:-1], idx[1:]):
            L = e - s
            if L <= 0:
                continue
            if L >= 2:
                prev_obs[s] = observations[s]
                prev_obs[s + 1 : e] = observations[s : e - 1]
                next_obs[e - 1] = observations[e - 1]
                next_obs[s : e - 1] = observations[s + 1 : e]

                mask_next[s : e - 1, 0] = 1.0
                if L >= 3:
                    mask_t[s + 1 : e - 1, 0] = 1.0

        return prev_obs, next_obs, mask_next, mask_t

    # ----------------- IO -----------------
    @staticmethod
    def save(nets, save_path, suffix=""):
        filetype = ".pt"
        for name, net in nets.items():
            path = Path(save_path, name + suffix + filetype)
            torch.save(net, path)
            print("Saved {} at {}".format(name, path))
        return

    @ray.remote
    @torch.no_grad()
    @staticmethod
    def sample(env_fn, policy, critic, gamma, lam, iteration_count, max_steps, max_traj_len, deterministic):
        """
        Collect transitions. STORE RAW actions in memory; ENV receives transformed actions if available.
        """
        env = env_fn()
        if hasattr(env, "robot"):
            env.robot.iteration_count = iteration_count

        memory = PPOBuffer(policy.state_dim, policy.action_dim, gamma, lam, size=max_traj_len * 2)
        memory_full = False

        while not memory_full:
            reset_out = env.reset()
            if isinstance(reset_out, tuple) and len(reset_out) == 2:
                obs0, _info = reset_out
            else:
                obs0 = reset_out

            state = torch.tensor(obs0, dtype=torch.float32)
            done = False
            traj_len = 0

            if hasattr(policy, 'init_hidden_state'):
                policy.init_hidden_state()
            if hasattr(critic, 'init_hidden_state'):
                critic.init_hidden_state()
            if hasattr(policy, 'reset_filter'):
                policy.reset_filter()

            while not done and traj_len < max_traj_len:
                if hasattr(policy, "act_and_env"):
                    action_raw, action_env = policy.act_and_env(state, deterministic=deterministic)
                else:
                    action_raw = policy(state, deterministic=deterministic)
                    action_env = action_raw

                value = critic(state)

                step_out = env.step(action_env.numpy().copy())
                if len(step_out) == 4:
                    next_state, reward, done, _ = step_out
                else:
                    next_state, reward, terminated, truncated, _ = step_out
                    done = bool(terminated or truncated)

                reward_t = torch.tensor(reward, dtype=torch.float32)
                memory.store(state, action_raw, reward_t, value, done)
                memory_full = (len(memory) >= max_steps)

                state = torch.tensor(next_state, dtype=torch.float32)
                traj_len += 1

            value = critic(state)
            memory.finish_path(last_val=(not done) * value)

        return memory.get_data()

    def sample_parallel(self, *args, deterministic=False):
        """
        IMPORTANT FIX:
        - traj_idx must be offset per worker before concatenation.
        """
        max_steps = (self.batch_size // self.n_proc)
        worker_args = (self.gamma, self.lam, self.iteration_count, max_steps, self.max_traj_len, deterministic)
        args = args + worker_args

        workers = [self.sample.remote(*args) for _ in range(self.n_proc)]
        result = ray.get(workers)

        aggregated = {}
        offset = 0
        traj_cat = []
        first = True

        for r in result:
            n = r["states"].shape[0]
            for k, v in r.items():
                if k == "traj_idx":
                    continue
                aggregated.setdefault(k, []).append(v)

            traj = r["traj_idx"].clone()
            traj = traj + offset
            if first:
                traj_cat.append(traj)
                first = False
            else:
                traj_cat.append(traj[1:])
            offset += n

        data = {k: torch.cat(vs, dim=0) for k, vs in aggregated.items()}
        data["traj_idx"] = torch.cat(traj_cat, dim=0)

        class Data:
            def __init__(self, d):
                for key, value in d.items():
                    setattr(self, key, value)

        return Data(data)

    def update_actor_critic(
        self,
        obs_batch,
        action_batch,
        return_batch,
        advantage_batch,
        mask,
        mirror_observation=None,
        mirror_action=None,
        jerk_batch=None,
        prev_obs_batch=None,
        next_obs_batch=None,
        asap_mask_next=None,
        asap_mask_t=None,
    ):
        pdf = self.policy.distribution(obs_batch)
        log_probs = pdf.log_prob(action_batch).sum(-1, keepdim=True)

        old_pdf = self.old_policy.distribution(obs_batch)
        old_log_probs = old_pdf.log_prob(action_batch).sum(-1, keepdim=True)

        ratio = (log_probs - old_log_probs).exp()
        cpi_loss = ratio * advantage_batch * mask
        clip_loss = ratio.clamp(1.0 - self.clip, 1.0 + self.clip) * advantage_batch * mask
        ppo_actor_loss = -torch.min(cpi_loss, clip_loss).mean()

        reg_loss = torch.zeros_like(ppo_actor_loss)
        if self.action_mode in ("reg", "layer+reg") and self.reg_lambda > 0.0 and (jerk_batch is not None):
            reg_loss = self.reg_lambda * jerk_batch.mean()
        actor_loss = ppo_actor_loss + reg_loss

        clip_fraction = torch.mean((torch.abs(ratio - 1) > self.clip).float()).item()

        values = self.critic(obs_batch)
        critic_loss = F.mse_loss(return_batch, values)

        entropy_penalty = -(pdf.entropy().sum(-1, keepdim=True) * mask).mean()

        deterministic_actions = self._policy_deterministic(obs_batch)
        if mirror_observation is not None and mirror_action is not None:
            if self.recurrent:
                mir_obs = torch.stack([mirror_observation(obs_batch[i, :, :]) for i in range(obs_batch.shape[0])])
                mirror_actions = self._policy_deterministic(mir_obs)
            else:
                mir_obs = mirror_observation(obs_batch)
                mirror_actions = self._policy_deterministic(mir_obs)

            mirror_actions = mirror_action(mirror_actions)
            mirror_loss = (deterministic_actions - mirror_actions).pow(2).mean()
        else:
            mirror_loss = torch.zeros_like(actor_loss)

        if self.base_policy is not None:
            try:
                imitation_actions = self.base_policy(obs_batch, deterministic=True)
            except TypeError:
                imitation_actions = self.base_policy(obs_batch)
            imitation_loss = (imitation_actions - deterministic_actions).pow(2).mean()
        else:
            imitation_loss = torch.zeros_like(actor_loss)

        # ---------------- ASAP losses (if enabled) ----------------
        asap_pred_loss = torch.zeros_like(actor_loss)
        asap_smooth_loss = torch.zeros_like(actor_loss)
        asap_t_loss = torch.zeros_like(actor_loss)

        asap_enabled = self.asap_enabled
        if asap_enabled:
            if obs_batch.ndim == 3:
                T = obs_batch.shape[0]

                prev_obs = obs_batch.clone()
                next_obs = obs_batch.clone()
                prev_obs[1:] = obs_batch[:-1]
                next_obs[:-1] = obs_batch[1:]

                m = mask.float() if torch.is_tensor(mask) else torch.ones((T, obs_batch.shape[1], 1), device=obs_batch.device)
                m_next = m.clone()
                m_next[-1] = 0.0
                m_next[:-1] = m[:-1] * m[1:]

                m_t = torch.zeros_like(m)
                if T >= 3:
                    m_t[1:-1] = m[1:-1] * m[:-2] * m[2:]

                pred_next = self._predict_next_action_env(obs_batch)
                if pred_next is not None:
                    target_next = self._policy_deterministic(next_obs).detach()

                    if self.lam_p > 0.0:
                        per = 0.5 * (pred_next - target_next).pow(2).mean(dim=-1, keepdim=True)
                        denom = m_next.sum().clamp_min(1.0)
                        asap_pred_loss = self.lam_p * (per * m_next).sum() / denom

                    if self.lam_s > 0.0:
                        pi_next = self._policy_deterministic(next_obs)
                        per = 0.5 * (pi_next - pred_next.detach()).pow(2).mean(dim=-1, keepdim=True)
                        denom = m_next.sum().clamp_min(1.0)
                        asap_smooth_loss = self.lam_s * (per * m_next).sum() / denom

                if self.lam_t > 0.0:
                    pi = self._policy_deterministic(obs_batch)
                    pi_prev = self._policy_deterministic(prev_obs)
                    pi_next = self._policy_deterministic(next_obs)

                    derv = 0.5 * (2.0 * pi - pi_next - pi_prev).pow(2)
                    delta = (pi_next - pi_prev) + 1e-4
                    hdelta = torch.tanh((1.0 / delta).pow(2)).detach()

                    per = (derv * hdelta).mean(dim=-1, keepdim=True)
                    denom = m_t.sum().clamp_min(1.0)
                    asap_t_loss = self.lam_t * (per * m_t).sum() / denom

            else:
                if next_obs_batch is not None:
                    m_next = asap_mask_next if asap_mask_next is not None else torch.ones((obs_batch.shape[0], 1), device=obs_batch.device)
                    m_t = asap_mask_t if asap_mask_t is not None else torch.zeros((obs_batch.shape[0], 1), device=obs_batch.device)

                    pred_next = self._predict_next_action_env(obs_batch)
                    if pred_next is not None:
                        target_next = self._policy_deterministic(next_obs_batch).detach()

                        if self.lam_p > 0.0:
                            per = 0.5 * (pred_next - target_next).pow(2).mean(dim=-1, keepdim=True)
                            denom = m_next.sum().clamp_min(1.0)
                            asap_pred_loss = self.lam_p * (per * m_next).sum() / denom

                        if self.lam_s > 0.0:
                            pi_next = self._policy_deterministic(next_obs_batch)
                            per = 0.5 * (pi_next - pred_next.detach()).pow(2).mean(dim=-1, keepdim=True)
                            denom = m_next.sum().clamp_min(1.0)
                            asap_smooth_loss = self.lam_s * (per * m_next).sum() / denom

                    if self.lam_t > 0.0 and prev_obs_batch is not None:
                        pi = self._policy_deterministic(obs_batch)
                        pi_prev = self._policy_deterministic(prev_obs_batch)
                        pi_next = self._policy_deterministic(next_obs_batch)

                        derv = 0.5 * (2.0 * pi - pi_next - pi_prev).pow(2)
                        delta = (pi_next - pi_prev) + 1e-4
                        hdelta = torch.tanh((1.0 / delta).pow(2)).detach()
                        per = (derv * hdelta).mean(dim=-1, keepdim=True)

                        denom = m_t.sum().clamp_min(1.0)
                        asap_t_loss = self.lam_t * (per * m_t).sum() / denom

        actor_loss = actor_loss + asap_pred_loss + asap_smooth_loss + asap_t_loss

        with torch.no_grad():
            log_ratio = log_probs - old_log_probs
            approx_kl_div = torch.mean((ratio - 1) - log_ratio)

        self.actor_optimizer.zero_grad()
        (
            actor_loss
            + self.mirror_coeff * mirror_loss
            + self.imitate_coeff * imitation_loss
            + self.ent_coeff * entropy_penalty
        ).backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip)
        self.actor_optimizer.step()

        if (self.lam_p > 0.0 or self.lam_s > 0.0) and self.asap_tau > 0.0:
            self._polyak_asap_targets()

        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()

        return (
            actor_loss.detach(),
            entropy_penalty.detach(),
            critic_loss.detach(),
            approx_kl_div.detach(),
            mirror_loss.detach(),
            imitation_loss.detach(),
            clip_fraction,
            reg_loss.detach(),
            asap_pred_loss.detach(),
            asap_smooth_loss.detach(),
            asap_t_loss.detach(),
        )

    def evaluate(self, env_fn, nets, itr, num_batches=5):
        for net in nets.values():
            net.eval()

        eval_batches = []
        for _ in range(num_batches):
            batch = self.sample_parallel(env_fn, *nets.values(), deterministic=True)
            eval_batches.append(batch)

        self.save(nets, self.save_path, "_" + repr(itr))

        eval_ep_rewards = [float(i) for b in eval_batches for i in b.ep_rewards]
        avg_eval_ep_rewards = np.mean(eval_ep_rewards)
        if self.highest_reward < avg_eval_ep_rewards:
            self.highest_reward = avg_eval_ep_rewards
            self.save(nets, self.save_path)

        return eval_batches

    def train(self, env_fn, n_itr):
        self.actor_optimizer = optim.Adam(self.policy.parameters(), lr=self.lr, eps=self.eps)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.lr, eps=self.eps)

        if (self.lam_p > 0.0 or self.lam_s > 0.0) and self.asap_tau > 0.0:
            self._init_asap_targets()

        train_start_time = time.time()

        obs_mirr, act_mirr = None, None
        if hasattr(env_fn(), 'mirror_observation'):
            obs_mirr = env_fn().mirror_clock_observation
        if hasattr(env_fn(), 'mirror_action'):
            act_mirr = env_fn().mirror_action

        for itr in range(n_itr):
            print(f"********** Iteration {itr} ************")

            self.policy.train()
            self.critic.train()
            self.iteration_count = itr

            sample_start_time = time.time()
            policy_ref = ray.put(self.policy)
            critic_ref = ray.put(self.critic)
            batch = self.sample_parallel(env_fn, policy_ref, critic_ref)

            observations = batch.states.float()
            actions = batch.actions.float()
            returns = batch.returns.float()
            values = batch.values.float()

            num_samples = len(observations)
            elapsed = time.time() - sample_start_time
            print(f"Sampling took {elapsed:.2f}s for {num_samples} steps.")

            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + self.eps)

            jerk_full = None
            if self.action_mode in ("reg", "layer+reg") and self.reg_lambda > 0.0:
                da = actions[1:] - actions[:-1]
                jerk_vals = torch.mean(da * da, dim=-1)
                jerk_full = torch.cat([torch.zeros_like(jerk_vals[:1]), jerk_vals], dim=0).unsqueeze(-1)

            prev_obs_full = next_obs_full = mask_next_full = mask_t_full = None
            if (not self.recurrent) and self.asap_enabled:
                prev_obs_full, next_obs_full, mask_next_full, mask_t_full = self._build_prev_next_from_trajidx(
                    observations, batch.traj_idx
                )

            minibatch_size = self.minibatch_size or num_samples
            self.total_steps += num_samples

            self.old_policy.load_state_dict(self.policy.state_dict())

            optimizer_start_time = time.time()

            actor_losses = []
            entropies = []
            critic_losses = []
            kls = []
            mirror_losses = []
            imitation_losses = []
            clip_fractions = []
            reg_losses = []

            asap_p_losses = []
            asap_s_losses = []
            asap_t_losses = []

            for epoch in range(self.epochs):
                if self.recurrent:
                    random_indices = SubsetRandomSampler(range(len(batch.traj_idx) - 1))
                    sampler = BatchSampler(random_indices, minibatch_size, drop_last=False)
                else:
                    random_indices = SubsetRandomSampler(range(num_samples))
                    sampler = BatchSampler(random_indices, minibatch_size, drop_last=True)

                for indices in sampler:
                    if self.recurrent:
                        obs_batch       = [observations[int(batch.traj_idx[i]):int(batch.traj_idx[i+1])] for i in indices]
                        action_batch    = [actions[int(batch.traj_idx[i]):int(batch.traj_idx[i+1])] for i in indices]
                        return_batch    = [returns[int(batch.traj_idx[i]):int(batch.traj_idx[i+1])] for i in indices]
                        advantage_batch = [advantages[int(batch.traj_idx[i]):int(batch.traj_idx[i+1])] for i in indices]
                        mask            = [torch.ones_like(r) for r in return_batch]

                        obs_batch       = pad_sequence(obs_batch, batch_first=False)
                        action_batch    = pad_sequence(action_batch, batch_first=False)
                        return_batch    = pad_sequence(return_batch, batch_first=False)
                        advantage_batch = pad_sequence(advantage_batch, batch_first=False)
                        mask            = pad_sequence(mask, batch_first=False)

                        jerk_batch      = None
                        prev_obs_batch  = None
                        next_obs_batch  = None
                        asap_mask_next  = None
                        asap_mask_t     = None
                    else:
                        obs_batch       = observations[indices]
                        action_batch    = actions[indices]
                        return_batch    = returns[indices]
                        advantage_batch = advantages[indices]
                        mask            = 1

                        jerk_batch = jerk_full[indices] if jerk_full is not None else None

                        prev_obs_batch = prev_obs_full[indices] if prev_obs_full is not None else None
                        next_obs_batch = next_obs_full[indices] if next_obs_full is not None else None
                        asap_mask_next = mask_next_full[indices] if mask_next_full is not None else None
                        asap_mask_t    = mask_t_full[indices] if mask_t_full is not None else None

                    scalars = self.update_actor_critic(
                        obs_batch, action_batch, return_batch, advantage_batch, mask,
                        mirror_observation=obs_mirr, mirror_action=act_mirr, jerk_batch=jerk_batch,
                        prev_obs_batch=prev_obs_batch, next_obs_batch=next_obs_batch,
                        asap_mask_next=asap_mask_next, asap_mask_t=asap_mask_t,
                    )

                    (
                        actor_loss, entropy_penalty, critic_loss, approx_kl_div,
                        mirror_loss, imitation_loss, clip_fraction,
                        reg_loss, asap_p, asap_s, asap_t
                    ) = scalars

                    actor_losses.append(actor_loss.item())
                    entropies.append(entropy_penalty.item())
                    critic_losses.append(critic_loss.item())
                    kls.append(approx_kl_div.item())
                    mirror_losses.append(mirror_loss.item())
                    imitation_losses.append(imitation_loss.item())
                    clip_fractions.append(clip_fraction)
                    reg_losses.append(reg_loss.item())

                    asap_p_losses.append(asap_p.item())
                    asap_s_losses.append(asap_s.item())
                    asap_t_losses.append(asap_t.item())

            elapsed = time.time() - optimizer_start_time
            print(f"Optimizer took: {elapsed:.2f}s")

            sys.stdout.write("-" * 37 + "\n")
            sys.stdout.write("| %15s | %15s |\n" % ('Mean Eprew', "%8.5g" % torch.mean(batch.ep_rewards)))
            sys.stdout.write("| %15s | %15s |\n" % ('Mean Eplen', "%8.5g" % torch.mean(batch.ep_lens)))
            sys.stdout.write("| %15s | %15s |\n" % ('Actor loss', "%8.3g" % np.mean(actor_losses)))
            sys.stdout.write("| %15s | %15s |\n" % ('Critic loss', "%8.3g" % np.mean(critic_losses)))
            sys.stdout.write("| %15s | %15s |\n" % ('Mirror loss', "%8.3g" % np.mean(mirror_losses)))
            sys.stdout.write("| %15s | %15s |\n" % ('Imitation loss', "%8.3g" % np.mean(imitation_losses)))
            sys.stdout.write("| %15s | %15s |\n" % ('Mean KL Div', "%8.3g" % np.mean(kls)))
            sys.stdout.write("| %15s | %15s |\n" % ('Mean Entropy', "%8.3g" % np.mean(entropies)))
            sys.stdout.write("| %15s | %15s |\n" % ('Clip Fraction', "%8.3g" % np.mean(clip_fractions)))
            if len(reg_losses) > 0 and self.reg_lambda > 0.0:
                sys.stdout.write("| %15s | %15s |\n" % ('Reg loss', "%8.3g" % np.mean(reg_losses)))
            if self.asap_enabled:
                sys.stdout.write("| %15s | %15s |\n" % ('ASAP p', "%8.3g" % np.mean(asap_p_losses)))
                sys.stdout.write("| %15s | %15s |\n" % ('ASAP s', "%8.3g" % np.mean(asap_s_losses)))
                sys.stdout.write("| %15s | %15s |\n" % ('ASAP t', "%8.3g" % np.mean(asap_t_losses)))
            sys.stdout.write("-" * 37 + "\n")
            sys.stdout.flush()

            elapsed = time.time() - train_start_time
            iter_avg = elapsed / (itr + 1)
            ETA = round((n_itr - itr) * iter_avg)
            print(
                "Total time elapsed: {:.2f}s. Total steps: {} (fps={:.2f}. iter-avg={:.2f}s. ETA={})".format(
                    elapsed, self.total_steps, self.total_steps / max(elapsed, 1e-8), iter_avg, datetime.timedelta(seconds=ETA)
                )
            )

            do_eval = ((itr + 1) % 2 == 0)
            if do_eval:
                nets = {"actor": self.policy, "critic": self.critic}
                evaluate_start = time.time()
                eval_batches = self.evaluate(env_fn, nets, itr)
                eval_time = time.time() - evaluate_start

                eval_ep_lens = [float(i) for b in eval_batches for i in b.ep_lens]
                eval_ep_rewards = [float(i) for b in eval_batches for i in b.ep_rewards]
                avg_eval_ep_lens = np.mean(eval_ep_lens)
                avg_eval_ep_rewards = np.mean(eval_ep_rewards)
                print("====EVALUATE EPISODE====")
                print(
                    "(Episode length:{:.3f}. Reward:{:.3f}. Time taken:{:.2f}s)".format(
                        avg_eval_ep_lens, avg_eval_ep_rewards, eval_time
                    )
                )

                self.writer.add_scalar("Eval/mean_reward", avg_eval_ep_rewards, itr)
                self.writer.add_scalar("Eval/mean_episode_length", avg_eval_ep_lens, itr)

            self.writer.add_scalar("Loss/actor", np.mean(actor_losses), itr)
            self.writer.add_scalar("Loss/critic", np.mean(critic_losses), itr)
            self.writer.add_scalar("Loss/mirror", np.mean(mirror_losses), itr)
            self.writer.add_scalar("Loss/imitation", np.mean(imitation_losses), itr)
            self.writer.add_scalar("Train/mean_reward", torch.mean(batch.ep_rewards), itr)
            self.writer.add_scalar("Train/mean_episode_length", torch.mean(batch.ep_lens), itr)
            if len(reg_losses) > 0 and self.reg_lambda > 0.0:
                self.writer.add_scalar("Loss/reg", np.mean(reg_losses), itr)
            if self.asap_enabled:
                self.writer.add_scalar("Loss/asap_pred", np.mean(asap_p_losses), itr)
                self.writer.add_scalar("Loss/asap_smooth", np.mean(asap_s_losses), itr)
                self.writer.add_scalar("Loss/asap_temp", np.mean(asap_t_losses), itr)
