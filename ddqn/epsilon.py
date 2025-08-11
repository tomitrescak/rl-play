import numpy as np
from collections import deque, Counter
from dataclasses import dataclass

# -------------------------------
# Rolling utilities
# -------------------------------
class EMA:
    def __init__(self, alpha):
        self.alpha = alpha
        self.v = None
    def update(self, x):
        self.v = x if self.v is None else self.alpha * x + (1 - self.alpha) * self.v
        return self.v

class RollingWindow:
    def __init__(self, size):
        self.d = deque(maxlen=size)
    def add(self, x): self.d.append(x)
    def mean(self):  return float(np.mean(self.d)) if self.d else 0.0
    def std(self):   return float(np.std(self.d)) if self.d else 0.0
    def last(self):  return self.d[-1] if self.d else 0.0
    def len(self):   return len(self.d)

# -------------------------------
# Replay buffer monitor hooks
# -------------------------------
@dataclass
class ReplaySignal:
    buffer_size: int
    buffer_max: int
    # how many samples in last X steps (recency bias)
    frac_recent: float
    # policy action entropy (0..log(A)), estimated from last N action choices
    action_entropy: float
    # TD error stats from latest train batch
    td_mean: float
    td_std: float
    # reward tracking
    reward_ema: float
    reward_trend: float  # delta EMA over recent window (positive = improving)

class ReplayMonitor:
    def __init__(self, num_actions, buffer_max, recent_horizon=5000, entropy_window=2000, reward_alpha=0.01):
        self.num_actions = num_actions
        self.buffer_max = buffer_max
        self.recent_horizon = recent_horizon
        self.entropy_window = entropy_window

        self._step = 0
        self._buffer_size = 0
        self._recent_counter = 0
        self._recent_steps = deque(maxlen=recent_horizon)  # 1 per step, mark 1 if a transition landed here

        self._actions = deque(maxlen=entropy_window)
        self._td = RollingWindow(512)         # recent TD errors
        self._reward_ema = EMA(reward_alpha)  # smoothed return
        self._reward_trend = RollingWindow(200)

    def on_env_step(self, action, stored_transition=True):
        """Call each env step. Set stored_transition=True if you pushed to buffer."""
        self._step += 1
        self._actions.append(action)
        flag = 1 if stored_transition else 0
        self._recent_steps.append(flag)

    def on_buffer_size(self, size):
        self._buffer_size = size

    def on_train_batch(self, td_errors):
        """td_errors: 1D array of (target - Q(s,a)) BEFORE the fit step"""
        td_errors = np.asarray(td_errors, dtype=np.float32)
        for e in td_errors:
            self._td.add(float(e))

    def on_episode_end(self, episode_return):
        prev = self._reward_ema.v if self._reward_ema.v is not None else episode_return
        cur = self._reward_ema.update(episode_return)
        self._reward_trend.add(cur - prev)

    def _action_entropy(self):
        if not self._actions:
            return np.log(self.num_actions)
        counts = Counter(self._actions)
        p = np.array([counts.get(a, 0) for a in range(self.num_actions)], dtype=np.float32)
        p = p / max(1, np.sum(p))
        p = np.clip(p, 1e-9, 1.0)
        return float(-np.sum(p * np.log(p)))

    def snapshot(self) -> ReplaySignal:
        frac_recent = float(np.mean(self._recent_steps)) if self._recent_steps else 0.0
        return ReplaySignal(
            buffer_size=self._buffer_size,
            buffer_max=self.buffer_max,
            frac_recent=frac_recent,
            action_entropy=self._action_entropy(),
            td_mean=self._td.mean(),
            td_std=self._td.std(),
            reward_ema=self._reward_ema.v if self._reward_ema.v is not None else 0.0,
            reward_trend=self._reward_trend.mean()
        )

# -------------------------------
# Adaptive epsilon scheduler
# -------------------------------
class AdaptiveEpsilon:
    def __init__(self, eps_start=1.0, eps_min=0.05, base_decay=1e-5,
                 min_buffer_warmup=5000, target_entropy_frac=0.6, num_actions=2):
        """
        eps decays roughly by: eps -= base_decay per step (modulated by signals)
        - min_buffer_warmup: steps to keep near eps_start until buffer is filled enough
        - target_entropy_frac: fraction of log(A) we try to maintain during early/mid training
        """
        self.eps = eps_start
        self.eps_start = eps_start
        self.eps_min = eps_min
        self.base_decay = base_decay
        self.min_buffer_warmup = min_buffer_warmup
        self.target_entropy = target_entropy_frac * np.log(num_actions)

        # internal momentum to avoid jitter
        self._decay_scale_ema = EMA(0.1)

    def update(self, step, sig: ReplaySignal):
        # 1) Warmup: keep ε high until buffer reasonably full
        buffer_fill = sig.buffer_size / max(1, sig.buffer_max)
        warmup_factor = 1.0 if (step < self.min_buffer_warmup or buffer_fill < 0.2) else 0.0

        # 2) Entropy control: if policy already too deterministic, slow/stop decay
        ent_ratio = sig.action_entropy / max(1e-6, self.target_entropy)  # ~1.0 means good exploration
        entropy_scale = np.clip(ent_ratio, 0.2, 1.5)

        # 3) Recency: if most samples are from recent steps, exploration might be collapsing -> slow decay
        # (We want a mix; if frac_recent > 0.7, reduce decay)
        recency_scale = 1.0 - 0.5 * np.clip(sig.frac_recent - 0.5, 0.0, 0.5)  # 1.0..0.75

        # 4) Learning stability: large TD std -> unstable; reduce decay; improving rewards -> increase decay
        td_std = sig.td_std
        td_scale = 1.0 / (1.0 + 3.0 * np.tanh(td_std))   # ~ (0,1], smaller when std large
        reward_boost = 1.0 + np.clip(sig.reward_trend, -1.0, 1.0) * 0.5  # 0.5..1.5

        # Combine scales
        decay_scale = (1.0 - 0.9 * warmup_factor) * entropy_scale * recency_scale * td_scale * reward_boost
        decay_scale = np.clip(decay_scale, 0.0, 2.0)
        decay_scale = self._decay_scale_ema.update(decay_scale)  # smooth

        # 5) Update epsilon
        self.eps = max(self.eps_min, self.eps - self.base_decay * decay_scale)

        # 6) Optional small recovery: if reward trend negative AND entropy is low, bump ε a bit
        if sig.reward_trend < -1e-3 and sig.action_entropy < 0.5 * self.target_entropy:
            self.eps = min(self.eps + 5 * self.base_decay, 1.0)

        return self.eps, {
            "buffer_fill": buffer_fill,
            "entropy": sig.action_entropy,
            "td_std": sig.td_std,
            "reward_trend": sig.reward_trend,
            "decay_scale": decay_scale,
        }