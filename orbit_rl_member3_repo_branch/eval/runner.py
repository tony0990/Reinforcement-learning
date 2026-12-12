"""Evaluation runner: identical seeds and settings for every agent; no learning during evaluation."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .agents import AgentUnavailable
from .metrics import EpisodeRecord, UnnecessaryCriterion, aggregate


@dataclass
class AgentResult:
    name: str
    available: bool
    reason: str = ""
    records: List[EpisodeRecord] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


def run_episode(env, agent, seed: int, criterion: UnnecessaryCriterion, max_steps: Optional[int] = None) -> EpisodeRecord:
    obs, info = env.reset(seed=seed)
    agent.reset(seed)
    prev_info: Optional[dict] = info
    dv_tot = pulses = steps = man = unn = collisions = 0
    dv_tot = 0.0
    miss: List[float] = []
    ret = 0.0
    comps: Dict[str, float] = {}
    threats = int(info.get("threats_spawned_total", 0))
    survived = True
    energy = 0.0
    shield_interventions = 0
    collision_tracking_status = "none"
    while True:
        policy_info = env.agent_info(info) if hasattr(env, "agent_info") else info
        action = agent.act(obs, policy_info)
        obs, r, terminated, truncated, info = env.step(action)
        steps += 1
        ret += float(r)
        dv = info.get("dv", 0.0)
        dv_tot += float(dv) if isinstance(dv, (int, float)) and math.isfinite(dv) else 0.0
        pulses += int(info.get("pulses", 0) or 0)
        energy += float(info.get("pulse_energy_j", 0.0))
        shield_interventions = int(info.get("shield_interventions", 0))
        is_m, is_u, _ = criterion.classify(info, prev_info)
        man += int(is_m); unn += int(is_u)
        miss.extend(float(d) for d in info.get("miss_events", []) if math.isfinite(d))
        for k, v in (info.get("reward_components") or {}).items():
            comps[k] = comps.get(k, 0.0) + float(v)
        threats = int(info.get("threats_spawned_total", threats))
        if info.get("collision", False):
            collisions += 1; survived = False
            diagnostics = info.get("collision_diagnostics", [])
            collision_tracking_status = ("untracked" if any(not d["tracked_before_action"] for d in diagnostics)
                                         else "tracked" if diagnostics else "unknown")
        elif terminated and not truncated:
            survived = False                      # early end without collision (e.g. slot lost) = not completed
        prev_info = info
        if terminated or truncated or (max_steps is not None and steps >= max_steps):
            break
    return EpisodeRecord(agent=getattr(agent, "name", "agent"), seed=seed, steps=steps, survived=survived,
                         collisions=collisions, threats=threats, dv_total=dv_tot, pulses=pulses, maneuvers=man,
                         unnecessary=unn, miss_distances=miss, ret=ret, components=comps,
                         sensor_energy_j=energy, shield_interventions=shield_interventions,
                         collision_tracking_status=collision_tracking_status)


def evaluate_agent(env_factory: Callable[[], Any], agent_factory: Callable[[], Any], name: str, seeds: Sequence[int],
                   criterion: Optional[UnnecessaryCriterion] = None, max_steps: Optional[int] = None) -> AgentResult:
    """Evaluate one agent on ``seeds`` in a *fresh* evaluation environment (never the training env)."""
    criterion = criterion or UnnecessaryCriterion()
    try:
        agent = agent_factory()
    except AgentUnavailable as e:
        return AgentResult(name, False, reason=str(e))
    except Exception as e:                       # any other construction failure is also reported, not hidden
        return AgentResult(name, False, reason=f"{type(e).__name__}: {e}")
    agent.name = name
    env = env_factory()
    recs = []
    try:
        for s in seeds:
            recs.append(run_episode(env, agent, int(s), criterion, max_steps))
    except Exception as e:
        return AgentResult(name, False, reason=f"failed during evaluation: {type(e).__name__}: {e}")
    finally:
        if hasattr(env, "close"):
            env.close()
    return AgentResult(name, True, records=recs, metrics=aggregate(recs))


def evaluate_many(env_factory: Callable[[], Any], registry: Dict[str, Callable[[], Any]], seeds: Sequence[int],
                  criterion: Optional[UnnecessaryCriterion] = None, max_steps: Optional[int] = None,
                  names: Optional[Sequence[str]] = None) -> Dict[str, AgentResult]:
    out: Dict[str, AgentResult] = {}
    for n in (names or list(registry)):
        if n not in registry:
            out[n] = AgentResult(n, False, reason="not registered")
            continue
        out[n] = evaluate_agent(env_factory, registry[n], n, seeds, criterion, max_steps)
    return out
