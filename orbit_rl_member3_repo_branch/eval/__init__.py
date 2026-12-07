"""Reusable evaluation suite for ORBIT-RL agents (Member 3)."""
from .metrics import (EpisodeRecord, UnnecessaryCriterion, aggregate, wilson_interval, bootstrap_ci, METRIC_KEYS)
from .agents import (AgentAdapter, AgentUnavailable, RandomAgent, NeverManoeuvreAgent, CallableAgent, SB3Adapter,
                     build_registry)
from .runner import evaluate_agent, evaluate_many, AgentResult

__all__ = ["EpisodeRecord", "UnnecessaryCriterion", "aggregate", "wilson_interval", "bootstrap_ci", "METRIC_KEYS",
           "AgentAdapter", "AgentUnavailable", "RandomAgent", "NeverManoeuvreAgent", "CallableAgent", "SB3Adapter",
           "build_registry", "evaluate_agent", "evaluate_many", "AgentResult"]
