import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# ------------------- utils -------------------
def _softplus_inv(y: torch.Tensor) -> torch.Tensor:
    y = torch.clamp(y, min=1e-6)
    return torch.log(torch.expm1(y))

def _ensure_2d(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Make (B, D); return (tensor, was_1d)."""
    if x.dim() == 1:
        return x.unsqueeze(0), True
    return x, False

# ------------------- linear bijector -------------------
class LinearBijector(nn.Module):
    """
    Learnable, invertible linear map y = x @ L^T (+ b),
    with L lower-triangular and diag(L)>0 via softplus.
    """
    def __init__(self, dim: int, init_identity: bool = True, bias: bool = False, eps: float = 1e-4):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.use_bias = bias
        self.tril = nn.Parameter(torch.zeros(dim, dim))
        if bias:
            self.b = nn.Parameter(torch.zeros(dim))
        if init_identity:
            with torch.no_grad():
                target = torch.ones(dim) * (1.0 - eps)
                diag0 = _softplus_inv(target)
                self.tril.zero_()
                self.tril.diagonal().copy_(diag0)

    def _L(self) -> torch.Tensor:
        L = torch.tril(self.tril)
        diag = torch.diagonal(L)
        diag_pos = F.softplus(diag) + self.eps
        L = L - torch.diag(diag) + torch.diag(diag_pos)
        return L

    def forward(self, a_raw: torch.Tensor) -> torch.Tensor:
        a_raw, was_1d = _ensure_2d(a_raw)
        L = self._L()
        y = a_raw @ L.T
        if self.use_bias:
            y = y + self.b
        return y.squeeze(0) if was_1d else y

    def inverse(self, a_env: torch.Tensor) -> torch.Tensor:
        a_env, was_1d = _ensure_2d(a_env)
        L = self._L()
        y = a_env - self.b if self.use_bias else a_env
        # L is lower-triangular => L.T is UPPER-triangular
        X_T = torch.linalg.solve_triangular(L.T, y.T, upper=True)
        x = X_T.T
        return x.squeeze(0) if was_1d else x

    def logabsdet(self) -> torch.Tensor:
        L = self._L()
        return torch.log(torch.diagonal(L)).sum()

# ------------------- HC even conv (streaming/causal) -------------------
class HCEvenFIRCausal(nn.Module):
    """
    Causal approximation of the h-Hartley–cosine even convolution for online control.
    y[n] = (h/2)*(f0*x[n]) + h*sum_{m=1..M} f[m]*x[n-m]
    Maintains a per-env FIFO buffer of past actions (N envs).
    """
    def __init__(self, action_dim: int, M: int, h: float, num_envs: int = 1,
                 learnable: bool = False, device=None):
        super().__init__()
        self.A, self.M, self.h, self.N = action_dim, int(M), float(h), int(num_envs)
        f0 = torch.zeros(self.M + 1, device=device)
        f0[0] = 1.0  # pass-through init
        if learnable:
            self.f = nn.Parameter(f0)
        else:
            self.register_buffer("f", f0)
        buf = torch.zeros(self.N, self.M, self.A, device=device)  # x[n-1]..x[n-M]
        self.register_buffer("buf", buf)

    @torch.no_grad()
    def reset(self, env_ids=None):
        if env_ids is None:
            self.buf.zero_()
        else:
            self.buf[env_ids].zero_()

    def forward_step(self, x_cur_NA: torch.Tensor) -> torch.Tensor:
        """
        x_cur_NA: (N, A)  current (pre-filter) action per env.
        Returns y_cur_NA filtered.
        """
        N, A = x_cur_NA.shape
        assert N == self.N and A == self.A
        y = (self.h/2.0) * (self.f[0] * x_cur_NA)
        if self.M > 0:
            for m in range(1, self.M + 1):
                y = y + (self.h) * self.f[m] * self.buf[:, m-1, :]
            # shift buffer, insert current at position 0
            self.buf[:, 1:, :] = self.buf[:, :-1, :].clone()
            self.buf[:, 0, :] = x_cur_NA
        return y
