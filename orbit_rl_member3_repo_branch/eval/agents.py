"""Agent adapters: a uniform ``reset(seed)`` / ``act(obs, info)`` interface over heterogeneous agents.

Original agent implementations are never modified.  Evaluation is strictly inference: adapters call
only ``predict``-style methods with ``deterministic=True`` and never ``learn``/``update``.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional, Protocol

import numpy as np


class AgentUnavailable(RuntimeError):
    """Raised by a factory when an agent cannot be built (missing checkpoint/dependency)."""


class AgentAdapter(Protocol):
    name: str
    def reset(self, seed: Optional[int] = None) -> None: ...
    def act(self, obs: Any, info: Optional[dict] = None) -> Any: ...


class RandomAgent:
    """Uniform-random actions from the env action space (stand-in for Member 1's random agent)."""
    name = "random"

    def __init__(self, action_space) -> None:
        self.space = action_space
        self.rng = np.random.default_rng(0)

    def reset(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(0 if seed is None else seed + 7919)

    def act(self, obs, info=None):
        lo, hi = self.space.low, self.space.high
        return self.rng.uniform(lo, hi).astype(self.space.dtype)


class NeverManoeuvreAgent:
    """Zero thrust and no sensing pulse (stand-in for Member 1's never-manoeuvre agent)."""
    name = "never_manoeuvre"

    def __init__(self, action_space, pulse: bool = False) -> None:
        self.dim, self.pulse = action_space.shape[0], pulse

    def reset(self, seed=None) -> None: ...

    def act(self, obs, info=None):
        a = np.zeros(self.dim, dtype=np.float32)
        a[-1] = 1.0 if self.pulse else -1.0
        return a


class CallableAgent:
    """Wrap any ``fn(obs) -> action`` (optionally with ``reset_fn``)."""
    def __init__(self, name: str, fn: Callable[[Any], Any], reset_fn: Optional[Callable[[Optional[int]], None]] = None):
        self.name, self.fn, self.reset_fn = name, fn, reset_fn

    def reset(self, seed=None) -> None:
        if self.reset_fn:
            self.reset_fn(seed)

    def act(self, obs, info=None):
        return self.fn(obs)


class SB3Adapter:
    """Adapter for Stable-Baselines3 / sb3-contrib models (PPO, RecurrentPPO, SAC, DQN).

    * ``recurrent=True`` threads LSTM state and ``episode_start`` through ``predict``.
    * ``action_map`` converts DQN's integer action to the env action (Member 5's discrete wrapper).
    """
    def __init__(self, name: str, model: Any, recurrent: bool = False,
                 action_map: Optional[Callable[[int], Any]] = None) -> None:
        self.name, self.model, self.recurrent, self.action_map = name, model, recurrent, action_map
        pol = getattr(model, "policy", None)
        if pol is not None and hasattr(pol, "set_training_mode"):
            pol.set_training_mode(False)           # eval mode: no dropout/BN updates
        self._state = None
        self._start = np.array([True])

    def reset(self, seed=None) -> None:
        self._state, self._start = None, np.array([True])

    def act(self, obs, info=None):
        if self.recurrent:
            a, self._state = self.model.predict(obs, state=self._state, episode_start=self._start, deterministic=True)
            self._start = np.array([False])
        else:
            a, _ = self.model.predict(obs, deterministic=True)
        if self.action_map is not None:
            return self.action_map(int(np.asarray(a).item()))
        return a


def _load_sb3(kind: str, path: str):
    if not path or not os.path.exists(path):
        raise AgentUnavailable(f"checkpoint not found: {path!r}")
    try:
        if kind == "recurrent_ppo":
            from sb3_contrib import RecurrentPPO as C
        else:
            import stable_baselines3 as sb3
            C = {"ppo": sb3.PPO, "sac": sb3.SAC, "dqn": sb3.DQN}[kind]
    except ImportError as e:
        raise AgentUnavailable(f"missing dependency for {kind}: {e}")
    return C.load(path, device="cpu")


def build_registry(env, rule_based_factory: Callable[[str], Any], checkpoints: Optional[Dict[str, str]] = None,
                   dqn_action_map: Optional[Callable[[int], Any]] = None) -> Dict[str, Callable[[], Any]]:
    """name -> zero-arg factory.  A factory raises AgentUnavailable with a reason when it cannot run;
    the runner then records the agent as *unavailable* instead of fabricating a result."""
    ck = checkpoints or {}
    reg: Dict[str, Callable[[], Any]] = {
        "random": lambda: RandomAgent(env.action_space),
        "never_manoeuvre": lambda: NeverManoeuvreAgent(env.action_space),
        "rule_based_industry": lambda: rule_based_factory("industry"),
        "rule_based_conservative": lambda: rule_based_factory("conservative"),
    }
    for kind in ("ppo", "recurrent_ppo", "sac", "dqn"):
        reg[kind] = (lambda k=kind: SB3Adapter(k, _load_sb3(k, ck.get(k, "")), recurrent=(k == "recurrent_ppo"),
                                               action_map=dqn_action_map if k == "dqn" else None))
    return reg
