"""STAND-IN environment (NOT Member 1's OrbitEnv).

Implements the Section-3 interface contract so Member 3's code can be developed
and tested without the repository.  Swap it for the real OrbitEnv through the
``env_factory`` argument of the evaluation / ablation scripts.
"""
from .env import OrbitMockEnv, MockConfig, parse_observation

__all__ = ["OrbitMockEnv", "MockConfig", "parse_observation"]
