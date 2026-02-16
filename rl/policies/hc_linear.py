import torch
import torch.nn as nn

class HCScaleLayer(nn.Module):
    """
    Stateless, invertible per-dimension scaling: a_env = alpha ⊙ a_raw.
    If learnable=True, alpha is an nn.Parameter with softplus to keep >0.
    """
    def __init__(self, action_dim: int, init_alpha: float = 0.85, learnable: bool = False):
        super().__init__()
        init = torch.full((action_dim,), float(init_alpha))
        if learnable:
            # parameterize as softplus(beta) to ensure positivity
            self.beta = nn.Parameter(torch.log(torch.expm1(init.clamp(1e-4, 10.0))))
            self.learnable = True
        else:
            self.register_buffer("alpha_const", init)
            self.learnable = False

    def alpha(self):
        if self.learnable:
            return torch.nn.functional.softplus(self.beta)
        return self.alpha_const

    def forward(self, a_raw: torch.Tensor):
        return self.alpha() * a_raw

    def log_det_jacobian(self):
        # log|det(diag(alpha))| = sum log alpha_i
        return torch.sum(torch.log(self.alpha()))
