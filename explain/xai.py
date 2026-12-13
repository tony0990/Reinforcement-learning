"""Explainable AI for the DQN and SAC agents (Member 5).
 
Two methods, both run on the agent's REAL decisions:
 
  1. Permutation feature importance: shuffle one observation feature across many real
     states and measure how often the agent's decision changes. Big change = the agent
     relies on that feature.
  2. Rule-based explanation: for every decision, say in one sentence why the agent
     burned or coasted, using the same rule as the burn gate (is a tracked threat
     predicted to pass within 50 m in the next 20 s?).
 
Run from the repo root:
    python -m explain.xai --algo dqn --model models/dqn_gate --gate
    python -m explain.xai --algo sac --model models/sac_gate --gate
Use the SAME flags (--gate / --no-features) that the model was trained with.
"""
import argparse
import inspect
 
import numpy as np
 
from wrappers.burn_gate import HEAD, SLOT, risky_slots
 
RAW_LEN = HEAD + 8 * SLOT          # 63 numbers of the raw OrbitEnv observation
HEAD_NAMES = ["sat_x", "sat_y", "sat_z", "sat_vx", "sat_vy", "sat_vz", "fuel_fraction"]
SLOT_NAMES = ["rel_x", "rel_y", "rel_z", "rel_vx", "rel_vy", "rel_vz", "valid"]
 
 
def feature_names(n):
    """Readable name for each observation index. Raw part first; anything after index 63
    is the extra block added by MissFeatures (closest-approach time, miss distance, ...)."""
    names = list(HEAD_NAMES)
    for k in range(8):
        names += [f"slot{k}_{s}" for s in SLOT_NAMES]
    names += [f"extra_{i - RAW_LEN}" for i in range(RAW_LEN, n)]
    return names[:n]
 
 
def group_of(name):
    """Group features by TYPE, so the report has a handful of lines and not 111."""
    if name.startswith("extra_"):
        return "miss features (extra block)"
    if name.startswith("slot"):
        return "threat " + name.split("_", 1)[1]
    return "satellite " + name
 
 
# ----------------------------------------------------------------------------- setup
def build_env(algo, config, seed, gate, features):
    """Same environment stack the model was trained on (only passes the flags this repo supports)."""
    if algo == "dqn":
        from agents.dqn import make_env
    else:
        from agents.sac import make_env
    params = inspect.signature(make_env).parameters
    kwargs = {}
    if "reward" in params:
        try:                                   # Member 3's reward v1 if their folder is in the repo
            import orbit_rl_member3_repo_branch.rewards  # noqa: F401
            kwargs["reward"] = "v1"
        except ImportError:
            print("note: Member 3's reward not found, using the default reward (does not change decisions)")
    if "features" in params:
        kwargs["features"] = features
    if "gate" in params:
        kwargs["gate"] = gate
    return make_env(config, seed, **kwargs)
 
 
def load_model(algo, path):
    from stable_baselines3 import DQN, SAC
    return (DQN if algo == "dqn" else SAC).load(path)
 
 
def collect(model, env, episodes, seed):
    """Run the policy and keep every state it saw, the decision it made, and the raw obs."""
    obs_list, act_list = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs_list.append(np.array(obs, dtype=np.float32))
            act_list.append(np.array(action))
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
    return np.array(obs_list), np.array(act_list)
 
 
# ----------------------------------------------------------------------------- method 1
def decisions_differ(a, b, algo):
    """True per row where the decision changed (DQN: another choice; SAC: burn changed by > 0.25)."""
    if algo == "dqn":
        return a.reshape(len(a), -1)[:, 0] != b.reshape(len(b), -1)[:, 0]
    return np.abs(a - b).max(axis=1) > 0.25
 
 
def permutation_importance(model, obs, algo, repeats=5, seed=0):
    """Fraction of decisions that change when one group of features is shuffled across states."""
    rng = np.random.default_rng(seed)
    base, _ = model.predict(obs, deterministic=True)
    names = feature_names(obs.shape[1])
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(group_of(n), []).append(i)
    scores = {}
    for g, idx in groups.items():
        changed = []
        for _ in range(repeats):
            shuffled = obs.copy()
            shuffled[:, idx] = obs[rng.permutation(len(obs))][:, idx]
            new, _ = model.predict(shuffled, deterministic=True)
            changed.append(decisions_differ(base, new, algo).mean())
        scores[g] = float(np.mean(changed))
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))
 
 
# ----------------------------------------------------------------------------- method 2
def describe_action(action, algo):
    """Returns (burns: bool, text)."""
    from wrappers.discrete_actions import DIRECTIONS, STRENGTHS
    axes = ["+x", "-x", "+y", "-y", "+z", "-z"]
    if algo == "dqn":
        i = int(np.array(action).reshape(-1)[0])
        if i == 0:
            return False, "coast"
        if i == 19:
            return False, "sensing pulse"
        s, d = divmod(i - 1, len(DIRECTIONS))
        return True, f"burn {['low', 'medium', 'high'][s]} ({STRENGTHS[s]:.2f}) toward {axes[d]}"
    a = np.array(action, dtype=float).reshape(-1)[:3]
    strength = float(np.linalg.norm(a))
    if strength < 0.05:
        return False, "coast"
    j = int(np.argmax(np.abs(a)))
    return True, f"burn strength {strength:.2f} mainly toward {axes[2 * j + (0 if a[j] > 0 else 1)]}"
 
 
def worst_threat(raw, range_m, radius_m, horizon_s):
    """(slot, time to closest approach s, miss distance m) of the most dangerous tracked threat, or None."""
    mask = risky_slots(raw, range_m, radius_m, horizon_s)
    if not mask.any():
        return None
    slots = np.asarray(raw, dtype=float)[HEAD:].reshape(-1, SLOT)
    best = None
    for k in np.flatnonzero(mask):
        p, v = slots[k, 0:3] * range_m, slots[k, 3:6] * 1e3
        tca = -float(p @ v) / float(v @ v)
        miss = float(np.linalg.norm(p + v * tca))
        if best is None or miss < best[2]:
            best = (int(k), tca, miss)
    return best
 
 
def explain_decisions(model, env, algo, episodes, seed, gate, radius_m=50.0, horizon_s=20.0):
    range_m = float(env.unwrapped.cfg["sensor_range_m"])
    counts = {"burn_with_threat": 0, "burn_no_threat": 0, "coast_with_threat": 0, "coast_no_threat": 0}
    samples = {k: [] for k in counts}
    t = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            burns, what = describe_action(action, algo)
            threat = worst_threat(np.asarray(obs)[:RAW_LEN], range_m, radius_m, horizon_s)
            if burns and threat:
                key = "burn_with_threat"
                why = (f"threat in slot {threat[0]} is predicted to pass {threat[2]:.0f} m away in {threat[1]:.0f} s, "
                       f"so the agent chose to {what}")
            elif burns:
                key = "burn_no_threat"
                why = (f"agent asked to {what} but no tracked threat is predicted within {radius_m:.0f} m in {horizon_s:.0f} s"
                       + (" (the burn gate blocks this burn)" if gate else " (a wasted burn, or a blind dodge)"))
            elif threat:
                key = "coast_with_threat"
                why = (f"agent chose to {what} although the threat in slot {threat[0]} is predicted to pass "
                       f"{threat[2]:.0f} m away in {threat[1]:.0f} s (risky decision)")
            else:
                key = "coast_no_threat"
                why = f"agent chose to {what}: no tracked threat is predicted within {radius_m:.0f} m in {horizon_s:.0f} s"
            counts[key] += 1
            if len(samples[key]) < 3:
                samples[key].append(f"episode {ep}, step {t}: {why}")
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
            t += 1
        t = 0
    return counts, samples
 
 
# ----------------------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "sac"], required=True)
    ap.add_argument("--model", required=True, help="path of the saved model, e.g. models/dqn_gate")
    ap.add_argument("--config", default="configs/easy.yaml")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--gate", action="store_true", help="model was trained with the burn gate")
    ap.add_argument("--no-features", action="store_true", help="model was trained without MissFeatures")
    ap.add_argument("--out", default="explain_results")
    args = ap.parse_args()
 
    import os
    os.makedirs(args.out, exist_ok=True)
    model = load_model(args.algo, args.model)
    env = build_env(args.algo, args.config, args.seed, args.gate, not args.no_features)
    obs, acts = collect(model, env, args.episodes, args.seed)
    print(f"collected {len(obs)} real decisions, observation size {obs.shape[1]}")
 
    imp = permutation_importance(model, obs, args.algo)
    counts, samples = explain_decisions(model, env, args.algo, args.episodes, args.seed, args.gate)
    total = sum(counts.values())
 
    lines = [f"# XAI report: {args.algo.upper()} ({args.model})", "",
             f"{total} decisions from {args.episodes} episodes on {args.config}.", "",
             "## Method 1: permutation feature importance",
             "Share of decisions that change when this group of features is shuffled.", ""]
    lines += [f"- {g}: {100 * s:.1f}%" for g, s in imp.items()]
    lines += ["", "## Method 2: rule-based explanation of each decision", "",
              "Rule: is a tracked threat predicted to pass within 50 m in the next 20 s?", ""]
    labels = {"burn_with_threat": "burned, threat predicted close (justified)",
              "burn_no_threat": "burned, no close threat (wasted or blocked by the gate)",
              "coast_with_threat": "coasted, threat predicted close (risky)",
              "coast_no_threat": "coasted, no close threat (correct)"}
    for k, lab in labels.items():
        lines.append(f"- {lab}: {counts[k]} ({100 * counts[k] / max(total, 1):.1f}%)")
    lines += ["", "Example explanations:", ""]
    for k in labels:
        lines += [f"- {s}" for s in samples[k]]
    text = "\n".join(lines)
    print("\n" + text)
    path = os.path.join(args.out, f"xai_{args.algo}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
 
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = list(imp.items())[:12][::-1]
        plt.figure(figsize=(8, 5))
        plt.barh([g for g, _ in top], [100 * s for _, s in top])
        plt.xlabel("decisions changed when shuffled (%)")
        plt.title(f"Feature importance: {args.algo.upper()}")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, f"xai_{args.algo}.png"), dpi=150)
    except ImportError:
        print("matplotlib not installed: skipped the plot")
    print(f"\nsaved {path}")
 
 
if __name__ == "__main__":
    main()
 
