# utils/simple_smoothers.py
from collections import deque
from typing import Optional
import numpy as np

class _BaseSmoother:
    """Interface compatible with ActionSmoothingWrapper: reset() and __call__(a_t)->a_t_smooth."""
    def reset(self):
        pass
    def __call__(self, a):
        return a

class IdentitySmoother(_BaseSmoother):
    pass

class EmaSmoother(_BaseSmoother):
    """
    Exponential moving average: y_t = alpha * y_{t-1} + (1-alpha) * x_t
    alpha in [0,1). Larger alpha = heavier smoothing.
    """
    def __init__(self, action_dim: int, alpha: float = 0.6):
        self.action_dim = int(action_dim)
        self.alpha = float(alpha)
        self.y_prev: Optional[np.ndarray] = None

    def reset(self):
        self.y_prev = None

    def __call__(self, a):
        a = np.asarray(a, dtype=np.float32)
        if self.y_prev is None:
            self.y_prev = a.copy()
            return a
        y = self.alpha * self.y_prev + (1.0 - self.alpha) * a
        self.y_prev = y
        return y

class MovingAverageSmoother(_BaseSmoother):
    """
    K-tap box filter over recent actions (per joint).
    """
    def __init__(self, action_dim: int, K: int = 5):
        assert K >= 1 and int(K) == K
        self.action_dim = int(action_dim)
        self.K = int(K)
        self.buf: deque[np.ndarray] = deque(maxlen=self.K)

    def reset(self):
        self.buf.clear()

    def __call__(self, a):
        a = np.asarray(a, dtype=np.float32)
        if len(self.buf) == 0:
            # warm-start with zeros to avoid startup bias
            for _ in range(self.K-1):
                self.buf.append(np.zeros_like(a))
        self.buf.append(a)
        return np.mean(self.buf, axis=0).astype(np.float32)

class SavitzkyGolaySmoother(_BaseSmoother):
    """
    Savitzky-Golay polynomial smoother (optional; needs scipy).
    Returns the filtered *current* sample from the sliding window.
    """
    def __init__(self, action_dim: int, window: int = 7, poly: int = 2):
        assert window % 2 == 1 and window >= 3, "window must be odd >=3"
        assert poly >= 1 and poly < window, "poly < window"
        self.action_dim = int(action_dim)
        self.window = int(window)
        self.poly = int(poly)
        self.buf: deque[np.ndarray] = deque(maxlen=self.window)
        # lazy import to keep dependency optional
        try:
            from scipy.signal import savgol_filter  # noqa: F401
            self._has_scipy = True
        except Exception:
            self._has_scipy = False

    def reset(self):
        self.buf.clear()

    def __call__(self, a):
        a = np.asarray(a, dtype=np.float32)
        self.buf.append(a)
        if not self._has_scipy or len(self.buf) < self.window:
            # fallback (or warm-up): simple mean of what we have
            return np.mean(self.buf, axis=0).astype(np.float32)
        # shape (W, D)
        import numpy as _np
        from scipy.signal import savgol_filter
        X = _np.stack(list(self.buf), axis=0)
        Y = savgol_filter(X, window_length=self.window, polyorder=self.poly, axis=0, mode="interp")
        return Y[-1].astype(np.float32)
