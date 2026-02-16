# rl/components/hc_even_fir.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class HCEvenFIR(nn.Module):
    """
    Hartley–cosine even discrete convolution as symmetric depthwise Conv1d.

    y[n] = (h/2) * ( f[0]*x[n] + sum_{m=1..M} f[m]*(x[n+m] + x[n-m]) )

    Use on full sequences: x: (T, B, A) → y: (T, B, A) with reflect padding.
    """
    def __init__(self, action_dim: int, M: int, h: float, learnable: bool = False):
        super().__init__()
        self.A = action_dim
        self.M = int(M)
        self.h = float(h)
        f0 = torch.zeros(self.M + 1)
        f0[0] = 1.0  # pass-through init
        if learnable:
            self.f = nn.Parameter(f0)
        else:
            self.register_buffer("f", f0)

    def _build_weight(self, device):
        K = 2 * self.M + 1
        center = self.M
        w = torch.zeros(self.A, 1, K, device=device)
        # center
        w[:, 0, center] = (self.h / 2.0) * self.f[0]
        # symmetric sides
        for m in range(1, self.M + 1):
            val = (self.h / 2.0) * self.f[m]
            w[:, 0, center - m] = val
            w[:, 0, center + m] = val
        return w

    def forward(self, x_TBA: torch.Tensor) -> torch.Tensor:
        T, B, A = x_TBA.shape
        assert A == self.A
        x = x_TBA.permute(1, 2, 0)  # (B, A, T)
        w = self._build_weight(x.device)
        x_pad = F.pad(x, (self.M, self.M), mode="reflect")
        y = F.conv1d(x_pad, w, bias=None, stride=1, padding=0, groups=A)
        return y.permute(2, 0, 1)  # (T, B, A)


class HCEvenFIRCausal(nn.Module):
    """
    Causal approximation for online control (no future terms).
    Keeps a FIFO buffer of past actions per env (N=number of envs on this policy copy).

    y[n] = (h/2)*f[0]*x[n] + h * sum_{m=1..M} f[m] * x[n-m]
    (Because (h/2)*2 == h for the missing future term)
    """
    def __init__(self, action_dim: int, M: int, h: float, num_envs: int = 1,
                 learnable: bool = False, device=None):
        super().__init__()
        self.A = action_dim
        self.M = int(M)
        self.h = float(h)
        self.N = int(max(1, num_envs))
        f0 = torch.zeros(self.M + 1, device=device)
        f0[0] = 1.0
        if learnable:
            self.f = nn.Parameter(f0)
        else:
            self.register_buffer("f", f0)
        buf = torch.zeros(self.N, self.M, self.A, device=device)
        self.register_buffer("buf", buf)

    @torch.no_grad()
    def reset(self, env_ids=None):
        if env_ids is None:
            self.buf.zero_()
        else:
            self.buf[env_ids].zero_()

    def forward_step(self, x_cur):
        """
        x_cur: shape (A,) or (N, A) → returns same shape.
        """
        if x_cur.dim() == 1:
            x_cur = x_cur.unsqueeze(0)  # (1, A)
            squeeze_back = True
        else:
            squeeze_back = False

        N, A = x_cur.shape
        assert N == self.N and A == self.A

        y = (self.h / 2.0) * (self.f[0] * x_cur)
        if self.M > 0:
            # add past contributions
            for m in range(1, self.M + 1):
                y = y + (self.h) * self.f[m] * self.buf[:, m - 1, :]

            # shift buffer right; insert current at position 0
            # (clone not required; assign in-place with proper order)
            self.buf[:, 1:, :] = self.buf[:, :-1, :]
            self.buf[:, 0, :] = x_cur

        return y.squeeze(0) if squeeze_back else y
