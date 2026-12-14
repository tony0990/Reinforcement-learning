"""Environment factories for training and evaluation (Member 4).

Everything the worker processes need is a module-level function / functools.partial, so it
pickles under Windows' "spawn" start method. Call build_vec_env() only under
`if __name__ == "__main__":`.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from training.components import build_env
from training.curriculum import CurriculumWrapper
from training.dodge import GATE_HORIZON_S, GATE_RADIUS_M, DodgeWrapper


def _make_env(config, components, initial_stage, monitor_file):
    env = build_env(config, components)         # workers build their own env (+ the other members' modules)
    env = CurriculumWrapper(env, initial_stage)  # no-op unless a stage is set
    comp = components or {}
    if comp.get("burn_gate") or comp.get("threat_features"):
        env = DodgeWrapper(env, gate=bool(comp.get("burn_gate")), features=bool(comp.get("threat_features")),
                           radius_m=comp.get("gate_radius") or GATE_RADIUS_M,
                           horizon_s=comp.get("gate_horizon") or GATE_HORIZON_S)
    if monitor_file is not None:
        Path(monitor_file).parent.mkdir(parents=True, exist_ok=True)
    # "collision" and "stage" end up in the monitor CSV, which plot_curves.py reads
    return Monitor(env, monitor_file, info_keywords=("collision", "stage"))


def build_vec_env(config, n_envs=8, seed=0, vec="dummy", normalize=True, components=None,
                  initial_stage=None, log_dir=None, gamma=0.99):
    """Training env: n_envs copies of OrbitEnv (+ curriculum wrapper + monitor), optionally normalised.

    config      path to a YAML or a dict, passed to OrbitEnv (the base config the stages override)
    components  which sensor/tracker/shield/reward to plug in, as strings (see training/components.py)
    vec         "dummy" (one process, fine: the env does ~15k steps/s) or "subproc"
    """
    thunks = [partial(_make_env, config, components, initial_stage,
                      None if log_dir is None else str(Path(log_dir) / f"env_{i}"))
              for i in range(n_envs)]
    venv = SubprocVecEnv(thunks) if vec == "subproc" else DummyVecEnv(thunks)
    venv.seed(seed)
    if normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=gamma)
    return venv


def build_eval_env(config, components=None, normalize=True):
    """One env, no monitor, frozen normalisation stats (copied from the training env before each eval)."""
    venv = DummyVecEnv([partial(_make_env, config, components, None, None)])
    if normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
    return venv
