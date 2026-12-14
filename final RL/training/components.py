"""Plug the other members' modules into the training environment (Member 4).

Nobody else's code is edited: Member 2's sensor/tracker/shield and Member 3's reward are named on
the command line as "module:Name" strings, and every env (training workers and the eval env)
builds them itself. Plain strings/dicts, so it pickles under Windows' "spawn". No torch here.

    components = dict(
        reward="member3",                        # preset, or "module:function_or_class"
        reward_kwargs={},                        # member3: RewardConfig overrides; class: ctor kwargs
        sensor="sensing.sensor:ActiveSensor",    # a class; built as Class(**sensor_kwargs)
        sensor_kwargs={"range_m": 800000},
        tracker="tracking.kalman:KalmanTracker", tracker_kwargs={"dt": 1.0},
        shield="safety.shield:SafetyShield",     shield_kwargs={},
        extra_path=["orbit_rl_member3_repo_branch"],   # folders to add to sys.path (optional)
    )
"""
from __future__ import annotations

import importlib
import inspect
import sys


def resolve(spec: str):
    mod, _, name = spec.partition(":")
    if not mod or not name:
        raise ValueError(f"'{spec}' must look like 'package.module:Name'")
    return getattr(importlib.import_module(mod), name)


def find_member3() -> str | None:
    """Make Member 3's `rewards` package importable. Returns the folder that was added to sys.path
    (None if it was already importable). Raises ImportError with instructions if it cannot be found.

    Looks (1) on sys.path (a `rewards/` folder in the project root works), (2) in
    orbit_rl_member3_repo_branch/ (how it sits on their branch), (3) in the local git branch
    origin/feature/member-3, extracted to a temp folder."""
    import os
    import subprocess
    import tempfile
    try:
        importlib.import_module("rewards")
        return None
    except ImportError:
        pass
    sub = "orbit_rl_member3_repo_branch"
    if os.path.isdir(os.path.join(sub, "rewards")):
        sys.path.insert(0, sub)
        importlib.import_module("rewards")
        return sub
    for ref in ("origin/feature/member-3", "feature/member-3", "member-3"):
        tmp = tempfile.mkdtemp(prefix="m3_")
        git = subprocess.run(f"git archive {ref} {sub}/rewards | tar -x -C \"{tmp}\"", shell=True, capture_output=True)
        path = os.path.join(tmp, sub)
        if git.returncode == 0 and os.path.isdir(os.path.join(path, "rewards")):
            sys.path.insert(0, path)
            importlib.import_module("rewards")
            return path
    raise ImportError("Member 3's `rewards` package was not found (not importable, not in "
                      "orbit_rl_member3_repo_branch/, not in git branch origin/feature/member-3). "
                      "Run `git fetch origin`, merge their branch, or pass --extra-path <folder containing rewards/>. "
                      "To train with Member 1's placeholder reward on purpose, use --reward placeholder.")


def member3_reward(env_cfg, **overrides):
    """Member 3's reward configured for OrbitEnv. Do NOT use the module-level `rewards.reward`
    function instead: it has the generic defaults (wrong state key, per-step pulse flag, no horizon)."""
    from rewards import OrbitReward, RewardConfig
    return OrbitReward(RewardConfig.for_orbit_env(env_cfg, **overrides))


def build_env(config, components: dict | None = None):
    """OrbitEnv with the requested sensor / tracker / shield / reward plugged in."""
    from env.orbit_env import OrbitEnv
    comp = components or {}
    for p in comp.get("extra_path") or []:
        if p not in sys.path:
            sys.path.insert(0, p)
    kwargs = {}
    for key in ("sensor", "tracker", "shield"):
        if comp.get(key):
            kwargs[key] = resolve(comp[key])(**(comp.get(f"{key}_kwargs") or {}))
    env = OrbitEnv(config, **kwargs)
    spec, rkw = comp.get("reward"), comp.get("reward_kwargs") or {}
    if spec == "placeholder":
        spec = None
    if spec == "member3":
        env.reward_fn = member3_reward(env.cfg, **rkw)
    elif spec:
        obj = resolve(spec)
        if inspect.isclass(obj):
            env.reward_fn = obj(**rkw)
        elif rkw:
            raise ValueError("--reward-kwargs only works with 'member3' or a reward class")
        else:
            env.reward_fn = obj
    return env


def describe(env) -> list[str]:
    """What is actually plugged in, plus warnings the person training should read."""
    name = lambda o: type(o).__name__ if not inspect.isfunction(o) else o.__name__
    out = [f"reward : {name(env.reward_fn)}", f"sensor : {name(env.sensor)}",
           f"tracker: {name(env._tracker_arg) if env._tracker_arg is not None else 'HoldTracker (stub)'}",
           f"shield : {name(env.shield)}"]
    mod = sys.modules.get(type(env.reward_fn).__module__)
    if getattr(mod, "__file__", None) and name(env.reward_fn) != "default_reward":
        out.append(f"         (reward code from {mod.__file__})")
    if name(env.reward_fn) == "default_reward":
        out.append("WARNING: reward is Member 1's placeholder default_reward (use --reward member3)")
    if not (hasattr(env.sensor, "set_noise_scale") or hasattr(env.sensor, "noise_scale")):
        out.append(f"WARNING: {name(env.sensor)} has no set_noise_scale()/noise_scale, "
                   "so the curriculum's sensor_noise has no effect")
    return out
