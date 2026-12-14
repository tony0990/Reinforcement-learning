"""Export trained models to numpy (.npz) so the app and the .exe run without torch.

    python -m agents.export              every model found in models/zoo/ -> models/policies/
    python -m agents.export --check      also checks numpy actions == stable-baselines3 actions
"""
from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path

import numpy as np

ZOO = Path("models/zoo")
OUT = Path("models/policies")


def _layers(*modules):
    """Flatten Linear / activation modules into (W, b, activation) triples."""
    import torch.nn as nn
    flat = []
    for m in modules:
        flat += list(m) if isinstance(m, nn.Sequential) else [m]
    out = []
    for m in flat:
        if isinstance(m, nn.Linear):
            out.append([m.weight.detach().cpu().numpy().astype(np.float64),
                        m.bias.detach().cpu().numpy().astype(np.float64), "linear"])
        elif isinstance(m, nn.Tanh):
            out[-1][2] = "tanh"
        elif isinstance(m, nn.ReLU):
            out[-1][2] = "relu"
        elif isinstance(m, (nn.Identity, nn.Flatten)):
            continue
        else:
            raise TypeError(f"unsupported layer {m}")
    return out


def _put(d, prefix, layers):
    d[f"{prefix}_n"] = len(layers)
    d[f"{prefix}_acts"] = np.array([a for _, _, a in layers])
    for i, (W, b, _) in enumerate(layers):
        d[f"{prefix}_W{i}"], d[f"{prefix}_b{i}"] = W, b


def _lstm(d, prefix, lstm):
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in lstm.state_dict().items()}
    d[f"{prefix}_Wih"], d[f"{prefix}_Whh"] = sd["weight_ih_l0"], sd["weight_hh_l0"]
    d[f"{prefix}_b"] = sd["bias_ih_l0"] + sd["bias_hh_l0"]


def pick(algo, zoo=ZOO):
    run = Path(zoo) / algo
    for model, norm in (("best_model.zip", "best_vecnormalize.pkl"), ("final_model.zip", "vecnormalize.pkl")):
        if (run / model).exists() and (run / norm).exists():
            return run / model, run / norm
    return None, None


def export(algo, model_path, norm_path, out=OUT):
    from stable_baselines3 import A2C, DQN, PPO, SAC
    cls = {"ppo": PPO, "marl": PPO, "a2c": A2C, "sac": SAC, "dqn": DQN}.get(algo)
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO as cls
    model = cls.load(model_path, device="cpu")
    with open(norm_path, "rb") as f:
        vn = pickle.load(f)
    d = dict(algo=algo, obs_mean=vn.obs_rms.mean.astype(np.float64), obs_var=vn.obs_rms.var.astype(np.float64),
             clip_obs=float(vn.clip_obs))
    p = model.policy
    if algo in ("ppo", "marl", "a2c"):
        _put(d, "pi", _layers(p.mlp_extractor.policy_net, p.action_net))
        _put(d, "vf", _layers(p.mlp_extractor.value_net, p.value_net))
    elif algo == "rppo":
        _lstm(d, "lstm", p.lstm_actor)
        if p.lstm_critic is not None:
            _lstm(d, "vlstm", p.lstm_critic)
        _put(d, "pi", _layers(p.mlp_extractor.policy_net, p.action_net))
        _put(d, "vf", _layers(p.mlp_extractor.value_net, p.value_net))
    elif algo == "sac":
        _put(d, "pi", _layers(p.actor.latent_pi, p.actor.mu))
        _put(d, "qf", _layers(p.critic.qf0))
    elif algo == "dqn":
        _put(d, "pi", _layers(p.q_net.q_net))
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / f"{algo}.npz", **d)
    return model, vn


def check(algo, model, vn, n=300):
    """numpy policy == SB3 deterministic policy on real observations."""
    from agents.runtime import load_policy
    from fleet.common import make_env
    env = make_env("discrete" if algo == "dqn" else "continuous", seed=4242)
    pol = load_policy(algo, OUT)
    obs, _ = env.reset(seed=4242)
    state, start, worst = None, np.array([True]), 0.0
    for _ in range(n):
        xn = vn.normalize_obs(obs[None])
        if algo == "rppo":
            a_ref, state = model.predict(xn, state=state, episode_start=start, deterministic=True)
            start = np.array([False])
        else:
            a_ref, _ = model.predict(xn, deterministic=True)
        a = pol.act(obs)
        worst = max(worst, float(np.max(np.abs(np.asarray(a_ref[0], float) - np.asarray(a, float)))))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset()
            pol.reset()
            state, start = None, np.array([True])
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--zoo", default=str(ZOO))
    a = ap.parse_args()
    for algo in ("dqn", "a2c", "ppo", "rppo", "sac", "marl"):
        mp, np_ = pick(algo, a.zoo)
        if mp is None:
            print(f"{algo:6s} no model yet")
            continue
        model, vn = export(algo, mp, np_)
        msg = f"{algo:6s} exported from {mp}"
        if a.check:
            msg += f"  max |numpy - sb3| = {check(algo, model, vn):.2e}"
        print(msg)
    for algo in ("qlearning", "sarsa"):
        src = Path(a.zoo) / f"{algo}.npz"
        if src.exists():
            shutil.copy(src, OUT / f"{algo}.npz")
            print(f"{algo:6s} copied")


if __name__ == "__main__":
    main()
