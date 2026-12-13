"""Evaluation and comparison of every agent (Phase 2/3 parts B, C and D) -> results/fleet/.

    python -m agents.evaluate                 everything (about 15 minutes)
    python -m agents.evaluate --episodes 30   fewer test episodes per agent

Single-agent test (identical seeds 100000.. for every agent, fresh environment, no learning):
    the eight RL agents (Q-learning, SARSA, DQN, A2C, PPO, Recurrent PPO, SAC, MAPPO) plus three
    baselines (Member 3's rule-based Pc-threshold agent, never-manoeuvre, random). Metrics are
    Member 3's definitions (eval/metrics.py): survival rate with Wilson interval, collisions per
    1000 threats, delta-v, miss distances, unnecessary-manoeuvre rate, pulses; plus average return,
    episode length, decision precision / recall (did it burn exactly when a collision was coming),
    inference latency, training steps and wall time, and learning curves (convergence).

Fleet test (FleetWorld: different orbits that cross, teammates as obstacles):
    every agent in one fleet, then four cooperation experiments with four satellites each:
    MAPPO vs independent PPO, shared sensing on / off, right of way on / off; and coasting satellites
    with no debris, right of way on / off, which isolates what the rule itself does at the crossings.

XAI (part D): global SHAP importance of the feature groups, rule-surrogate fidelity, and the
"fuel versus urgency" curve: how hard each agent burns as a function of the time left before impact.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np

from agents.runtime import INFO, ORDER, POLICY_DIR, available, load_policy
from fleet.common import FLEET_CONFIG, make_base, make_env, wrap
from wrappers.burn_gate import BurnGate, risky_slots
from wrappers.miss_features import MissFeatures

OUT = Path("results/fleet")
TEST_SEED0 = 100_000
RISK_M, RISK_TCA_S = 20.0, 20.0        # a step is "dangerous" if coasting leads to a < 20 m pass within 20 s
NAMES = {**{k: v[0] for k, v in INFO.items()}, "idle": "Never manoeuvre", "random": "Random"}
COLORS = {**{k: tuple(c / 255 for c in v[2]) for k, v in INFO.items()},
          "idle": (0.45, 0.45, 0.5), "random": (0.7, 0.55, 0.55)}


def _m3():
    import sys
    m3 = str(Path(__file__).resolve().parent.parent / "orbit_rl_member3_repo_branch")
    if m3 not in sys.path:
        sys.path.append(m3)
    from eval.metrics import EpisodeRecord, aggregate
    from eval.orbit_env_probe import OrbitEnvProbe
    return EpisodeRecord, aggregate, OrbitEnvProbe


# ------------------------------------------------------------------ agents
class Agent:
    """Common wrapper: act(obs) -> env action, with timing and a log of every burn decision."""

    def __init__(self, key, act, reset=lambda: None, kind="continuous"):
        self.key, self._act, self._reset, self.kind = key, act, reset, kind
        self.t_act, self.n_act = 0.0, 0

    def reset(self):
        self._reset()

    def act(self, obs):
        t = time.perf_counter()
        a = self._act(obs)
        self.t_act += time.perf_counter() - t
        self.n_act += 1
        return a


def make_agent(key, rng):
    if key in ORDER:
        pol = load_policy(key)
        return Agent(key, pol.act, pol.reset, pol.kind), pol
    if key == "idle":
        return Agent(key, lambda o: np.zeros(3, np.float32)), None
    if key == "random":
        return Agent(key, lambda o: rng.uniform(-1, 1, 3).astype(np.float32)), None
    if key == "rule":
        _, _, _ = _m3()
        from experiments.orbit_env_setup import rule_based_factory
        from env.orbit_env import load_config
        rb = rule_based_factory("industry", load_config(FLEET_CONFIG))
        return Agent(key, lambda o: rb.act(o[:63]), lambda: rb.reset(0), "rule"), None
    raise ValueError(key)


def make_test_env(kind):
    _, _, Probe = _m3()
    if kind == "rule":                         # its own pulse schedule and 4-number action; same burn gate
        return Probe(MissFeatures(BurnGate(make_base(FLEET_CONFIG))))
    return Probe(make_env(kind))


# ------------------------------------------------------------------ single-agent test
def run_single(key, episodes, rng):
    EpisodeRecord, aggregate, _ = _m3()
    agent, pol = make_agent(key, rng)
    env = make_test_env(agent.kind)
    raw = env.env.unwrapped
    rng_m = raw.cfg["sensor_range_m"]
    recs, burns, cls = [], [], dict(tp=0, fp=0, fn=0, tn=0)
    for ep in range(episodes):
        seed = TEST_SEED0 + ep
        obs, info = env.reset(seed=seed)
        agent.reset()
        steps = man = unn = collisions = pulses = 0
        dv_tot = ret = 0.0
        miss, survived = [], True
        threats = int(info.get("threats_spawned_total", 0))
        while True:
            danger = info.get("truth_min_miss_coast", math.inf) < RISK_M and info.get("truth_tca", math.inf) <= RISK_TCA_S
            o_before = obs
            obs, r, term, trunc, info = env.step(agent.act(obs))
            steps += 1
            ret += float(r)
            dv = float(info.get("dv", 0.0))
            dv_tot += dv
            pulses += int(info.get("pulses", 0) or 0)
            burn = dv > 1e-3
            man += burn
            unn += burn and not danger
            cls["tp" if burn and danger else "fp" if burn else "fn" if danger else "tn"] += 1
            if burn or risky_slots(np.asarray(o_before)[:63], rng_m).any():
                f = _urgency(o_before, rng_m)
                if f is not None:
                    burns.append((f[0], f[1], dv, np.asarray(o_before, np.float32)))
            miss.extend(float(d) for d in info.get("miss_events", []) if math.isfinite(d))
            threats = int(info.get("threats_spawned_total", threats))
            if info.get("collision"):
                collisions += 1
                survived = False
            elif term and not trunc:
                survived = False
            if term or trunc:
                break
        recs.append(EpisodeRecord(agent=key, seed=seed, steps=steps, survived=survived, collisions=collisions,
                                  threats=threats, dv_total=dv_tot, pulses=pulses, maneuvers=man, unnecessary=unn,
                                  miss_distances=miss, ret=ret))
    m = aggregate(recs)
    tp, fp, fn = cls["tp"], cls["fp"], cls["fn"]
    extra = dict(precision=tp / (tp + fp) if tp + fp else float("nan"),
                 recall=tp / (tp + fn) if tp + fn else float("nan"),
                 latency_ms=1e3 * agent.t_act / max(agent.n_act, 1),
                 mean_return=float(np.mean([r.ret for r in recs])), std_return=float(np.std([r.ret for r in recs])),
                 mean_length=float(np.mean([r.steps for r in recs])), episodes=episodes)
    return m, extra, burns, pol


def _urgency(obs, rng_m):
    """(time to closest approach s, predicted miss m) of the most urgent approaching tracked object."""
    best = None
    for k in range(8):
        s = np.asarray(obs[7 + 7 * k: 14 + 7 * k], float)
        if s[6] < 0.5:
            continue
        p, v = s[:3] * rng_m, s[3:6] * 1e3
        vv = v @ v
        if vv < 1e-9 or p @ v >= 0:
            continue
        t = -(p @ v) / vv
        mm = float(np.linalg.norm(p + v * t))
        if mm < 50 and (best is None or t < best[0]):
            best = (t, mm)
    return best


# ------------------------------------------------------------------ training cost and curves
def training_info(key):
    run = Path("models/zoo") / key
    out = dict(steps=float("nan"), hours=float("nan"))
    p = run / "train_info.json"
    if p.exists():
        d = json.loads(p.read_text())
        out.update(steps=d.get("steps_done", d.get("steps", float("nan"))), hours=d.get("seconds", float("nan")) / 3600)
    curve = Path("models/zoo") / f"{key}_curve.json"
    if curve.exists():
        log = json.loads(curve.read_text())
        out.update(steps=float(sum(l["length"] for l in log)), hours=log[-1]["time_s"] / 3600 if log else float("nan"),
                   episodes=len(log))
    return out


def learning_curve(key, window=300):
    """(env steps, rolling mean return, rolling survival) from the training logs."""
    import pandas as pd
    if key in ("qlearning", "sarsa"):
        p = Path("models/zoo") / f"{key}_curve.json"
        if not p.exists():
            return None
        df = pd.DataFrame(json.loads(p.read_text())).rename(columns={"ret": "r", "length": "l"})
        df["t"] = df["time_s"]
    else:
        files = sorted((Path("models/zoo") / key / "monitor").glob("*.csv"))
        if not files:
            return None
        parts = []
        for f in files:                       # resumed runs add files whose clock restarts: order by wall time
            with open(f) as fh:
                t_start = json.loads(fh.readline()[1:]).get("t_start", 0.0)
            d = pd.read_csv(f, skiprows=1)
            d["t"] = d["t"] + t_start
            parts.append(d)
        df = pd.concat(parts).sort_values("t")
        if "raw_return" in df:
            df["r"] = df["raw_return"]
    df["collision"] = df["collision"].astype(str).str.lower().isin(["true", "1", "1.0"])
    x = df["l"].cumsum().to_numpy()
    w = min(window, max(len(df) // 5, 1))
    return x, df["r"].rolling(w).mean().to_numpy(), 1 - df["collision"].astype(float).rolling(w).mean().to_numpy()


# ------------------------------------------------------------------ fleet tests
class _Coast:
    """A satellite that never steers: isolates what the right-of-way rule does on its own."""
    kind = "continuous"

    def act(self, obs):
        return np.zeros(3, np.float32)

    def reset(self):
        pass


def run_fleet(algos, ticks, seeds, shared=True, coord=True, debris=True):
    from fleet import world as W
    old = W.COORD_S
    if not coord:
        W.COORD_S = -1.0
    try:
        pols = [_Coast() if a == "idle" else load_policy(a) for a in algos]
        res = dict(hits=np.zeros(len(algos)), sat_hits=0, crossings=0, conj_hits=0, dodges=np.zeros(len(algos)),
                   dv=np.zeros(len(algos)), hold=np.zeros(len(algos)), hours=0.0)
        for seed in seeds:
            w = W.FleetWorld([p.kind for p in pols], shared_sensing=shared, seed=seed, max_steps=10 ** 9)
            obs = w.reset(seed)
            if not debris:                     # only the satellites themselves: isolates the crossings
                for b in w.bases:
                    b.generator.cfg["rate_per_step"] = 0.0
            for p in pols:
                p.reset()
            dead = [0] * len(pols)
            for _ in range(ticks):
                acts = [None if dead[i] else pols[i].act(obs[i]) for i in range(len(pols))]
                out = w.step(acts)
                for i, o in enumerate(out):
                    if o is None:
                        dead[i] -= 1
                        if dead[i] <= 0:
                            dead[i] = 0
                            obs[i] = w.reset_sat(i)
                            pols[i].reset()
                        continue
                    obs[i] = o[0]
                    if o[2]:
                        dead[i] = 5
                        res["hits"][i] += 1
                for ev in w.events:
                    if ev.get("kind") == "conjunction":
                        res["crossings"] += 1
                        res["conj_hits"] += int(ev["hit"])
                w.events.clear()
            for i, st in enumerate(w.stats):
                res["dodges"][i] += st["dodges"]
                res["dv"][i] += st["dv"]
                res["hold"][i] += st["hold_dv"]
            res["hours"] += ticks * w.dt / 3600
        return res
    finally:
        W.COORD_S = old


# ------------------------------------------------------------------ plots
def _bar(ax, keys, vals, err=None, fmt="{:.2f}", title="", ylabel=""):
    x = np.arange(len(keys))
    ax.bar(x, vals, color=[COLORS[k] for k in keys], yerr=err, capsize=3, ecolor="#9DB0C8", edgecolor="#0D1828", linewidth=0.6)
    ax.set_xticks(x, [NAMES[k] for k in keys], rotation=35, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
    ax.grid(axis="y", alpha=0.25)


def plots(rows, curves, urg, shap_imp, fleet, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#0D1828", "axes.facecolor": "#0D1828", "savefig.facecolor": "#0D1828",
                         "axes.edgecolor": "#2A3D5A", "axes.labelcolor": "#C9D6E6", "text.color": "#EAF0F7",
                         "xtick.color": "#9DB0C8", "ytick.color": "#9DB0C8", "grid.color": "#2A3D5A",
                         "legend.facecolor": "#17263B", "legend.edgecolor": "#2A3D5A", "font.size": 10,
                         "axes.titlesize": 12, "axes.titleweight": "bold"})
    keys = [r["key"] for r in rows]
    figs = []

    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    surv = [r["survival_rate"] for r in rows]
    lo = [r["survival_rate"] - r["survival_lo"] for r in rows]
    hi = [r["survival_hi"] - r["survival_rate"] for r in rows]
    _bar(axs[0, 0], keys, surv, [lo, hi], "{:.0%}", "Survival rate (95% Wilson CI)", "fraction of episodes")
    _bar(axs[0, 1], keys, [r["collisions_per_1000"] for r in rows], None, "{:.1f}", "Collisions per 1000 threats", "")
    _bar(axs[0, 2], keys, [r["mean_return"] for r in rows], [r["std_return"] for r in rows], "{:.0f}",
         "Average return (Member 3 reward)", "")
    _bar(axs[1, 0], keys, [r["dv_mean"] for r in rows], None, "{:.1f}", "Fuel: delta-v per episode", "m/s")
    _bar(axs[1, 1], keys, [r["precision"] for r in rows], None, "{:.2f}", "Burn precision (burned only when needed)", "")
    _bar(axs[1, 2], keys, [r["recall"] for r in rows], None, "{:.2f}", "Burn recall (burned whenever needed)", "")
    fig.suptitle("Single-satellite test: 8 RL agents and 3 baselines, identical seeds", fontsize=13)
    fig.tight_layout()
    figs.append(("comparison.png", fig))

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    _bar(axs[0], keys, [r["latency_ms"] for r in rows], None, "{:.2f}", "Inference time per decision", "ms")
    tk = [k for k in keys if np.isfinite(rows[keys.index(k)]["train_steps"])]
    _bar(axs[1], tk, [rows[keys.index(k)]["train_steps"] / 1e6 for k in tk], None, "{:.2f}", "Training experience",
         "million environment steps")
    _bar(axs[2], tk, [rows[keys.index(k)]["train_hours"] for k in tk], None, "{:.2f}", "Training wall time", "hours")
    fig.tight_layout()
    figs.append(("cost.png", fig))

    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    for k, c in curves.items():
        x, r, s = c
        axs[0].plot(x / 1e6, r, color=COLORS[k], label=NAMES[k], lw=1.4)
        axs[1].plot(x / 1e6, s, color=COLORS[k], label=NAMES[k], lw=1.4)
    axs[0].set(title="Learning curves: return (rolling mean)", xlabel="million environment steps", ylabel="return")
    axs[1].set(title="Learning curves: survival (rolling)", xlabel="million environment steps", ylabel="survival")
    for a in axs:
        a.grid(alpha=0.25)
        a.set_xscale("symlog", linthresh=0.05)
    axs[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    figs.append(("learning_curves.png", fig))

    from xai.explain import SAFE_M
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    t_bins = np.array([0, 2, 4, 6, 8, 10, 14, 20])
    n_bins = np.array([0, 0.25, 0.5, 1, 2, 4, 100])       # needed dv = (safe distance - miss) / time left
    for k, b in urg.items():
        if len(b) < 20:
            continue
        t = np.array([x[0] for x in b])
        miss = np.array([x[1] for x in b])
        dv = np.array([x[2] for x in b])
        need = np.clip(SAFE_M - miss, 0, None) / np.maximum(t, 0.5)
        for ax, x, edges, pos in ((axs[0], need, n_bins, None), (axs[1], t, t_bins, "mid")):
            xs, means = [], []
            for i, (lo_, hi_) in enumerate(zip(edges[:-1], edges[1:])):
                sel = (x >= lo_) & (x < hi_)
                if sel.sum() >= 5:
                    xs.append((lo_ + hi_) / 2 if pos else i)
                    means.append(dv[sel].mean())
            ax.plot(xs, means, "o-", color=COLORS[k], label=NAMES[k])
    axs[0].set_xticks(range(len(n_bins) - 1), ["< 0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", "> 4"])
    axs[0].set(title="Burn against the burn physics demands", xlabel="needed Δv (m/s) = (safe distance − miss) / time left",
               ylabel="burn (m/s per step)")
    axs[1].set(title="Burn against time left", xlabel="time left until closest approach (s)")
    for ax in axs:
        ax.grid(alpha=0.25)
    axs[1].legend(fontsize=8)
    fig.suptitle("Fuel versus urgency: average burn while an object is on a collision course")
    fig.tight_layout()
    figs.append(("fuel_vs_urgency.png", fig))

    if shap_imp:
        groups = ["nearest object", "2nd object", "other objects", "own position", "own velocity", "fuel"]
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ks = list(shap_imp)
        wbar = 0.8 / len(ks)
        for i, k in enumerate(ks):
            ax.bar(np.arange(len(groups)) + i * wbar, [shap_imp[k].get(g, 0) for g in groups], wbar,
                   color=COLORS[k], label=NAMES[k])
        ax.set_xticks(np.arange(len(groups)) + 0.4 - wbar / 2, groups)
        ax.set(title="Global SHAP importance: share of the burn decided by each input group",
               ylabel="mean |SHAP| share")
        ax.legend(fontsize=8, ncol=4)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        figs.append(("shap_importance.png", fig))

    if fleet:
        fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
        names = list(fleet["scenarios"])
        col_r = [fleet["scenarios"][n]["collisions_per_hour"] for n in names]
        col_c = [fleet["scenarios"][n]["crossing_collision_rate"] for n in names]
        axs[0].barh(names, col_r, color="#5b8bd0")
        axs[0].set(title="Collisions per satellite-hour (lower is better)")
        axs[1].barh(names, col_c, color="#d07a5b")
        axs[1].set(title="Orbit crossings that ended in a collision")
        for a in axs:
            a.grid(axis="x", alpha=0.25)
            a.invert_yaxis()
        fig.tight_layout()
        figs.append(("fleet_experiments.png", fig))

    for name, fig in figs:
        fig.savefig(out / name, dpi=130)
        plt.close(fig)
    return [n for n, _ in figs]


def shap_importance(pol, states, n=150):
    from xai.explain import shap
    acc = {}
    rng = np.random.default_rng(0)
    if len(states) > n:
        states = [states[i] for i in rng.choice(len(states), n, replace=False)]
    for o in states:
        _, val, phis = shap(pol, o)
        tot = sum(abs(p) for _, p in phis) or 1.0
        for g, p in phis:
            if g.startswith("object in slot"):
                k = int(g.split()[-1])
                g = "nearest object" if k == 1 else "2nd object" if k == 2 else "other objects"
            acc[g] = acc.get(g, 0.0) + abs(p) / tot
    return {g: v / max(len(states), 1) for g, v in acc.items()}


# ------------------------------------------------------------------ main
def main(episodes=60, fleet_ticks=5700, fleet_seeds=(1, 2, 3)):
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    keys = available() + ["rule", "idle", "random"]
    rows, urg, shap_imp, curves = [], {}, {}, {}
    for key in keys:
        t0 = time.time()
        m, extra, burns, pol = run_single(key, episodes, rng)
        ti = training_info(key) if key in ORDER else dict(steps=float("nan"), hours=float("nan"))
        s = m["survival_rate"]
        row = dict(key=key, name=NAMES[key], survival_rate=s["value"], survival_lo=s["ci95"][0], survival_hi=s["ci95"][1],
                   collisions_per_1000=m["collisions_per_1000_threats"]["value"],
                   dv_mean=m["total_dv"]["per_episode"]["mean"],
                   unnecessary_rate=m["unnecessary_maneuver_rate"]["value"],
                   pulses_mean=m["pulses"]["per_episode"]["mean"],
                   miss_median=m["miss_distance"]["median"] if "median" in m["miss_distance"] else float("nan"),
                   train_steps=ti["steps"], train_hours=ti["hours"], **extra)
        rows.append(row)
        urg[key] = [(b[0], b[1], b[2]) for b in burns]
        if pol is not None:
            states = [b[3] for b in burns if b[2] > 1e-3]
            if states:
                shap_imp[key] = shap_importance(pol, states)
            c = learning_curve(key)
            if c is not None:
                curves[key] = c
        print(f"{NAMES[key]:22s} survival {row['survival_rate']:.0%}  return {row['mean_return']:7.1f}  "
              f"dv {row['dv_mean']:5.1f}  precision {row['precision']:.2f} recall {row['recall']:.2f}  "
              f"({time.time() - t0:.0f} s)", flush=True)

    fleet = None
    algos = available()
    if algos:
        fleet = dict(scenarios={})
        tests = [("All agents, shared sensing + right of way", algos, True, True)]
        if "marl" in algos:
            tests += [("4x MAPPO (cooperative)", ["marl"] * 4, True, True),
                      ("4x MAPPO, no shared sensing", ["marl"] * 4, False, True),
                      ("4x MAPPO, no right of way", ["marl"] * 4, True, False)]
        if "ppo" in algos:
            tests += [("4x PPO (independent)", ["ppo"] * 4, True, True)]
        tests += [("4x coasting, no debris, right of way", ["idle"] * 4, True, True),
                  ("4x coasting, no debris, no right of way", ["idle"] * 4, True, False)]
        for name, al, shared, coord in tests:
            t0 = time.time()
            r = run_fleet(al, fleet_ticks, fleet_seeds, shared, coord, debris="coasting" not in name)
            sat_hours = r["hours"] * len(al)
            sc = dict(agents=al, shared=shared, right_of_way=coord, debris="coasting" not in name, collisions=int(r["hits"].sum()),
                      collisions_per_hour=float(r["hits"].sum() / sat_hours), crossings=int(r["crossings"]),
                      crossing_collisions=int(r["conj_hits"]),
                      crossing_collision_rate=float(r["conj_hits"] / max(r["crossings"], 1)),
                      dodges=int(r["dodges"].sum()), dv_per_hour=float(r["dv"].sum() / sat_hours),
                      hold_dv_per_hour=float(r["hold"].sum() / sat_hours), sat_hours=float(sat_hours))
            if name.startswith("All agents"):
                sc["per_agent"] = {a: dict(collisions=int(r["hits"][i]), dodges=int(r["dodges"][i]),
                                           dv=float(r["dv"][i])) for i, a in enumerate(al)}
            fleet["scenarios"][name] = sc
            print(f"fleet: {name:45s} collisions/h {sc['collisions_per_hour']:.2f}  crossings {sc['crossings']} "
                  f"(collided {sc['crossing_collisions']})  ({time.time() - t0:.0f} s)", flush=True)

    rules = {}
    for k in algos:
        p = POLICY_DIR / f"{k}_rules.json"
        if p.exists():
            d = json.loads(p.read_text())
            rules[k] = dict(r2=d.get("fidelity"), mae=d.get("mae"))
    files = plots(rows, curves, urg, shap_imp, fleet, OUT)
    _tables(rows, fleet, rules, shap_imp)
    (OUT / "results.json").write_text(json.dumps(dict(single=rows, fleet=fleet, surrogate=rules, shap=shap_imp,
                                                       episodes=episodes, plots=files), indent=1, default=float))
    print("wrote", OUT)


def _tables(rows, fleet, rules, shap_imp):
    import csv
    cols = ["name", "survival_rate", "survival_lo", "survival_hi", "collisions_per_1000", "mean_return", "std_return",
            "mean_length", "dv_mean", "unnecessary_rate", "precision", "recall", "pulses_mean", "latency_ms",
            "train_steps", "train_hours"]
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    f2 = lambda v, p="{:.2f}": "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else p.format(v)
    md = ["| Agent | Survival (95% CI) | Collisions / 1000 threats | Return | Episode length | dv m/s | "
          "Unnecessary burns | Precision | Recall | ms / decision | Training steps | Training h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['name']} | {r['survival_rate']:.0%} ({r['survival_lo']:.0%}-{r['survival_hi']:.0%}) | "
                  f"{f2(r['collisions_per_1000'], '{:.1f}')} | {r['mean_return']:.1f} | {r['mean_length']:.0f} | "
                  f"{r['dv_mean']:.1f} | {f2(r['unnecessary_rate'])} | {f2(r['precision'])} | {f2(r['recall'])} | "
                  f"{r['latency_ms']:.3f} | {f2(r['train_steps'] / 1e6 if math.isfinite(r['train_steps']) else float('nan'), '{:.2f}M')} | "
                  f"{f2(r['train_hours'])} |")
    if fleet:
        md += ["", "| Fleet experiment | Collisions / sat-hour | Orbit crossings | Crossing collisions | Dodges | "
               "Agent dv / sat-hour | Station-keeping dv / sat-hour |", "|---|---|---|---|---|---|---|"]
        for n, s in fleet["scenarios"].items():
            md.append(f"| {n} | {s['collisions_per_hour']:.2f} | {s['crossings']} | {s['crossing_collisions']} | "
                      f"{s['dodges']} | {s['dv_per_hour']:.1f} | {s['hold_dv_per_hour']:.1f} |")
    if rules:
        md += ["", "| Agent | Rule surrogate R2 | Mean abs. error (m/s) |", "|---|---|---|"]
        for k, v in rules.items():
            md.append(f"| {NAMES[k]} | {f2(v['r2'])} | {f2(v['mae'], '{:.3f}')} |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--fleet-ticks", type=int, default=5700)
    ap.add_argument("--fleet-seeds", type=int, default=3)
    a = ap.parse_args()
    main(a.episodes, a.fleet_ticks, tuple(range(1, a.fleet_seeds + 1)))
