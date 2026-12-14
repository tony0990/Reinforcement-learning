"""Shared wiring between Member 3's modules and the (mock or real) environment.

To use Member 1's real OrbitEnv, replace ``make_env_factory`` and ``parse_picture`` (the two
environment-specific seams); everything else is environment-agnostic.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np

from baselines import make_rule_based
from baselines.rule_based import ThreatPicture, Track
from eval.agents import build_registry
from orbit_mock import MockConfig, OrbitMockEnv, parse_observation
from rewards import RewardConfig, make_reward

TRAIN_SEEDS_START = 1000      # training seeds
TEST_SEEDS_START = 100000     # evaluation seeds (disjoint from training)


def make_env_factory(reward_cfg: Optional[RewardConfig] = None, mock_cfg: Optional[MockConfig] = None) -> Callable[[], OrbitMockEnv]:
    def factory() -> OrbitMockEnv:
        return OrbitMockEnv(mock_cfg or MockConfig(), reward_fn=make_reward(reward_cfg or RewardConfig()))
    return factory


def parse_picture(obs: np.ndarray) -> ThreatPicture:
    d = parse_observation(obs)
    return ThreatPicture([Track(t["pos"], t["vel"], t["sigma_pos"]) for t in d["tracks"]], d["sat_pos"], d["sat_vel"])


def rule_based_factory(kind: str):
    return make_rule_based(kind, parse=parse_picture)


def default_registry(env, checkpoints: Optional[Dict[str, str]] = None) -> Dict[str, Callable[[], Any]]:
    return build_registry(env, rule_based_factory, checkpoints)
