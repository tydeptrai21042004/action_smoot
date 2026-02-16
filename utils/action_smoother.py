# utils/action_smoother.py
import numpy as np

class HCSmoother:
    """
    Streaming Hann-windowed DCT-II smoother with Neumann-Laplacian gain
    and optional Wiener-like blend. Stateless to PPO; keeps its own ring buffer.
    """
    def __init__(self,
                 action_dim:int,
                 W:int=32, p:int=2,
                 gamma:float=0.18, delta:float=0.02,
                 rho:float=0.25, cap_c:float=0.85,
                 adaptive:bool=True, eta:float=0.6, sigma2:float=1e-2,
                 ema_alpha:float=0.9):
        self.D = action_dim
        self.W = W
        self.p = p
        self.gamma = gamma
        self.delta = delta
        self.rho = rho
        self.cap_c = cap_c
        self.adaptive = adaptive
        self.eta = eta
        self.sigma2 = sigma2
        self.ema_alpha = ema_alpha

        # DCT-II matrix (orthonormal)
        k = np.arange(W)
        n = np.arange(W)[:, None]
        U = np.cos(np.pi*(n+0.5)*k/ W)
        U[:,0] /= np.sqrt(2)
        self.U = U * np.sqrt(2/W)

        # Eigenvalues for Neumann Laplacian
        lam = 2 - 2*np.cos(np.pi*k/W)
        self.lam_p  = lam**p
        self.lam_2p = lam**(2*p)

        # Hann window
        self.w = 0.5 - 0.5*np.cos(2*np.pi*np.arange(W)/W)

        # buffers (D x W)
        self.buf = np.zeros((self.D, self.W), dtype=np.float64)
        self.filled = 0

        # simple EMA PSD estimate per bin (D x W)
        self.psd = np.ones((self.D, self.W), dtype=np.float64)*sigma2

    def reset(self):
        self.buf[:] = 0.0
        self.filled = 0
        self.psd[:] = self.sigma2

    def _isotonic_decrease(self, g):
        # per-dim isotonic (right-to-left non-increasing)
        for d in range(g.shape[0]):
            for k in range(1, g.shape[1]):
                if g[d,k] > g[d,k-1]:
                    g[d,k] = g[d,k-1]
        return g

    def __call__(self, a_t_np:np.ndarray) -> np.ndarray:
        a_t = np.asarray(a_t_np, dtype=np.float64).copy()
        assert a_t.shape[0] == self.D

        # push into ring buffer
        self.buf = np.roll(self.buf, -1, axis=1)
        self.buf[:, -1] = a_t
        self.filled = min(self.filled+1, self.W)
        if self.filled < self.W:
            return np.clip(a_t, -1.0, 1.0)  # not enough history yet

        # block per dim
        x = self.buf.copy()                                # (D,W)
        xw = x * self.w                                    # window
        X = xw @ self.U                                    # (D,W) analysis

        # prior gain
        Gp = 1.0/(1.0 + self.gamma*self.lam_p + self.delta*self.lam_2p)[None,:]  # (1,W)

        # optional Wiener-like
        if self.adaptive:
            # crude per-block power
            Sxx = X**2
            self.psd = self.ema_alpha*self.psd + (1-self.ema_alpha)*Sxx
            Gw = self.psd / (self.psd + self.sigma2)
            G = self.eta*Gw + (1-self.eta)*Gp
        else:
            G = Gp

        # cap top fraction
        cap_start = int(np.floor((1-self.rho)*self.W))
        G[:, cap_start:] = np.minimum(G[:, cap_start:], self.cap_c)
        G = self._isotonic_decrease(G)

        # synth
        Y = G * X
        y = Y @ self.U.T                                  # (D,W)
        a_hat = np.clip(y[:, -1], -1.0, 1.0)
        return a_hat.astype(np.float32)
