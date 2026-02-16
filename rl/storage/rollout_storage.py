import torch


class PPOBuffer:
    """
    Minimal PPO rollout buffer.
    Compatible with both:
      - store(state, action, reward, value, done)
      - store(state, action, reward, value, done, next_state)
    """

    def __init__(self, obs_len=1, act_len=1, gamma=0.99, lam=0.95, use_gae=False, size=1, device="cpu"):
        self.device = torch.device(device)

        # Use float32 tensors (torch zeros with dtype=float -> float64; avoid that)
        self.states  = torch.zeros(size, obs_len, dtype=torch.float32, device=self.device)
        self.actions = torch.zeros(size, act_len, dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros(size, 1,      dtype=torch.float32, device=self.device)
        self.values  = torch.zeros(size, 1,      dtype=torch.float32, device=self.device)
        self.returns = torch.zeros(size, 1,      dtype=torch.float32, device=self.device)
        self.dones   = torch.zeros(size, 1,      dtype=torch.float32, device=self.device)

        # Optional: store next_states if provided by caller
        self.next_states = torch.zeros(size, obs_len, dtype=torch.float32, device=self.device)

        self.gamma, self.lam = float(gamma), float(lam)
        self.use_gae = bool(use_gae)

        self.ptr = 0
        self.traj_idx = [0]

    def __len__(self):
        return self.ptr

    def store(self, state, action, reward, value, done, next_state=None):
        """
        Append one timestep of interaction.
        Accepts optional next_state for compatibility with other samplers.
        """
        if self.ptr >= self.states.shape[0]:
            # silent guard; caller usually controls max_steps
            return

        # Ensure tensors on correct device/dtype
        if not torch.is_tensor(state):
            state = torch.tensor(state, dtype=torch.float32, device=self.device)
        else:
            state = state.to(self.device, dtype=torch.float32)

        if not torch.is_tensor(action):
            action = torch.tensor(action, dtype=torch.float32, device=self.device)
        else:
            action = action.to(self.device, dtype=torch.float32)

        if not torch.is_tensor(reward):
            reward = torch.tensor(reward, dtype=torch.float32, device=self.device)
        else:
            reward = reward.to(self.device, dtype=torch.float32)

        if not torch.is_tensor(value):
            value = torch.tensor(value, dtype=torch.float32, device=self.device)
        else:
            value = value.to(self.device, dtype=torch.float32)

        done_val = float(done)

        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr, 0] = reward.view(-1)[0]
        self.values[self.ptr, 0] = value.view(-1)[0]
        self.dones[self.ptr, 0] = done_val

        if next_state is not None:
            if not torch.is_tensor(next_state):
                next_state = torch.tensor(next_state, dtype=torch.float32, device=self.device)
            else:
                next_state = next_state.to(self.device, dtype=torch.float32)
            self.next_states[self.ptr] = next_state

        self.ptr += 1

    def finish_path(self, last_val=None):
        """
        Compute returns for the most recent trajectory.
        (This matches your current PPO implementation which uses returns - values for advantages.)
        """
        self.traj_idx.append(self.ptr)

        start = self.traj_idx[-2]
        end   = self.traj_idx[-1]

        rewards = self.rewards[start:end, 0]

        if last_val is None:
            R = torch.tensor(0.0, device=self.device)
        else:
            if torch.is_tensor(last_val):
                R = last_val.view(-1)[0].to(self.device, dtype=torch.float32)
            else:
                R = torch.tensor(float(last_val), device=self.device)

        returns = torch.zeros_like(rewards)
        for i in range(len(rewards) - 1, -1, -1):
            R = self.gamma * R + rewards[i]
            returns[i] = R

        self.returns[start:end, 0] = returns

        # mark last step done for safety (keep your old behavior)
        if self.ptr > 0:
            self.dones[self.ptr - 1, 0] = 1.0

    def get_data(self):
        """
        Return collected data (up to ptr).
        """
        ep_lens = [j - i for i, j in zip(self.traj_idx, self.traj_idx[1:])]
        ep_rewards = [
            float(self.rewards[int(i):int(j)].sum().item())
            for i, j in zip(self.traj_idx, self.traj_idx[1:])
        ]

        data = {
            "states": self.states[:self.ptr],
            "actions": self.actions[:self.ptr],
            "rewards": self.rewards[:self.ptr],
            "values": self.values[:self.ptr],
            "returns": self.returns[:self.ptr],
            "dones": self.dones[:self.ptr],
            "traj_idx": torch.tensor(self.traj_idx, dtype=torch.int64, device="cpu"),
            "ep_lens": torch.tensor(ep_lens, dtype=torch.float32, device="cpu"),
            "ep_rewards": torch.tensor(ep_rewards, dtype=torch.float32, device="cpu"),
        }
        return data
