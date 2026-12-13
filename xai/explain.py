"""Explain one decision of any agent. numpy only, so it runs inside the app and the .exe.

Three methods, all applied to the thrust the agent actually commands (dv after the burn gate,
which is what costs fuel):

1. SHAP, exact Shapley values over feature groups. The observation is split into readable groups
   (own position, own velocity, fuel, and one group per tracked object). A group that is "absent"
   takes its calm value (at the slot, at rest, full tank, nothing in that track slot). With at most
   a few tracked objects the 2^groups coalitions are enumerated exactly in one batched forward pass,
   so the values are exact, not sampled. They add up to the burn size: f(x) - f(calm) = sum(phi).

2. Counterfactuals: "what if it had burned differently". Each tracked object is propagated in a
   straight line, the satellite with its velocity plus each alternative burn, and the closest
   approach and fuel (Tsiolkovsky) of every alternative are compared with the agent's choice,
   including the cheapest burn in the same direction that would still have been safe.

3. Rules: a shallow decision tree distilled from the agent's own behaviour (xai/surrogate.py)
   gives the IF-THEN rule that fired for this situation, with the tree's fidelity to the agent.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

HEAD, SLOT, K, F = 7, 7, 8, 6
RAW = HEAD + SLOT * K
G0 = 9.80665
SAFE_M = 15.0                  # the margin the team's features use as "safe" (MissFeatures.D_SAFE)
AXES = ["+x radial", "-x radial", "+y along-track", "-y along-track", "+z cross-track", "-z cross-track"]


def axis_name(v):
    v = np.asarray(v, float)
    if np.linalg.norm(v) < 1e-9:
        return "none"
    k = int(np.argmax(np.abs(v)))
    return AXES[2 * k + (0 if v[k] > 0 else 1)]


def grams(dv, mass_kg, isp_s):
    return 1000.0 * mass_kg * (1 - math.exp(-dv / (isp_s * G0)))


# ------------------------------------------------------------------ feature groups
def groups(obs):
    """[(name, indices)] for the groups present in this observation (empty track slots are left out:
    they equal their calm value, so their Shapley value is exactly 0)."""
    out = [("own position", list(range(0, 3))), ("own velocity", list(range(3, 6))), ("fuel", [6])]
    for k in range(K):
        if obs[HEAD + SLOT * k + 6] > 0.5:
            idx = list(range(HEAD + SLOT * k, HEAD + SLOT * (k + 1))) + list(range(RAW + F * k, RAW + F * (k + 1)))
            out.append((f"object in slot {k + 1}", idx))
    return out


def calm(obs):
    b = np.zeros_like(np.asarray(obs, float))
    b[6] = 1.0
    return b


def shap(policy, obs, max_groups=10):
    """Exact Shapley values of the burn size |dv| (m/s) over feature groups.
    Returns (base value, value, [(group name, phi)]) sorted by |phi|."""
    obs = np.asarray(obs, float)
    gs = groups(obs)[:max_groups]
    n = len(gs)
    base = calm(obs)
    masks = np.array(list(itertools.product([0, 1], repeat=n)), bool)            # (2^n, n)
    X = np.repeat(base[None], len(masks), 0)
    for j, (_, idx) in enumerate(gs):
        X[np.ix_(masks[:, j], idx)] = obs[idx]
    f = np.linalg.norm(policy.dv_batch(X), axis=1)                             # f[i]: mask i, first group = top bit
    idx = np.arange(len(masks))
    size = masks.sum(1)
    w = np.array([math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)])
    phi = np.zeros(n)
    for j in range(n):
        bit = 1 << (n - 1 - j)
        out = idx[(idx & bit) == 0]                                             # coalitions without group j
        phi[j] = float(np.sum(w[size[out]] * (f[out | bit] - f[out])))
    order = np.argsort(-np.abs(phi))
    return float(f[0]), float(f[-1]), [(gs[i][0], float(phi[i])) for i in order]


# ------------------------------------------------------------------ counterfactuals
def tracked(obs, range_m):
    """(slot, rel pos m, rel vel m/s) for every tracked object, read from the raw observation."""
    out = []
    for k in range(K):
        s = obs[HEAD + SLOT * k: HEAD + SLOT * (k + 1)]
        if s[6] > 0.5:
            out.append((k, np.asarray(s[0:3], float) * range_m, np.asarray(s[3:6], float) * 1e3))
    return out


def closest(rel_p, rel_v, dv, horizon=30.0):
    """Closest approach (miss m, time s) of one object if the satellite adds dv now (straight lines)."""
    v = rel_v - dv
    vv = float(v @ v)
    t = 0.0 if vv < 1e-12 else float(np.clip(-(rel_p @ v) / vv, 0.0, horizon))
    return float(np.linalg.norm(rel_p + v * t)), t


def worst(objs, dv):
    best = (math.inf, math.inf, None)
    for k, p, v in objs:
        if (p @ v) >= 0:                                      # already moving away
            continue
        m, t = closest(p, v, dv)
        if m < best[0]:
            best = (m, t, k)
    return best


def counterfactual(obs, dv, cfg, fuel_kg):
    """What-if table for this decision. dv: the burn the agent commanded (m/s, after the gate)."""
    dv = np.asarray(dv, float)
    objs = tracked(obs, cfg["sensor_range_m"])
    mass = cfg["dry_mass_kg"] + fuel_kg
    hard = cfg["sat_radius_m"] + 0.5
    mag = float(np.linalg.norm(dv))
    rows = []

    def row(label, d):
        m, t, k = worst(objs, d)
        rows.append(dict(label=label, dv=float(np.linalg.norm(d)), g=grams(float(np.linalg.norm(d)), mass, cfg["isp_s"]),
                         miss=m, t=t, slot=k, hit=m < hard, safe=m >= SAFE_M))
    row("coast", np.zeros(3))
    if mag > 1e-6:
        row("half the burn", dv * 0.5)
        row("agent's burn", dv)
        u = dv / mag
        lo, hi = 0.0, math.sqrt(3) * cfg["max_dv_per_step"]
        if rows[0]["miss"] < SAFE_M and worst(objs, u * hi)[0] >= SAFE_M:     # only when coasting was not safe
            for _ in range(30):                               # smallest safe burn along the same direction
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if worst(objs, u * mid)[0] >= SAFE_M else (mid, hi)
            row("cheapest safe burn", u * hi)
    else:
        row("agent's burn", dv)
    return rows, objs


def urgency(objs, safe=None):
    """The most urgent approaching object: distance (m), time to closest approach (s), predicted miss (m),
    and the sideways burn needed to push the pass out to a safe distance if it starts now and if it had
    started with 20 s to go. Needed burn ~ (safe - miss) / time: the nearer the object, the bigger the burn."""
    safe = SAFE_M if safe is None else safe
    m, t, k = worst(objs, np.zeros(3))
    if k is None or not math.isfinite(m) or m >= safe:
        return None
    p = next(p for kk, p, _ in objs if kk == k)
    t = max(t, 1.0)
    need = lambda tt: (safe - m) / max(tt, 1.0)
    return dict(slot=k, dist=float(np.linalg.norm(p)), t=t, miss=m, need_now=need(t), need_20=need(20.0))


def sentence(agent, rows, hard):
    """One or two plain sentences from the what-if table."""
    by = {r["label"]: r for r in rows}
    me, coast = by["agent's burn"], by["coast"]
    if me["dv"] < 1e-6:
        if coast["miss"] == math.inf:
            return f"{agent} coasts: nothing tracked is heading for it."
        if coast["hit"]:
            return (f"{agent} coasts although the tracked object would pass at {coast['miss']:.1f} m "
                    f"(hard radius {hard:.1f} m): a hit unless it reacts next step.")
        return f"{agent} coasts: the closest tracked pass is {coast['miss']:.0f} m away, so a burn would only waste fuel."
    txt = f"{agent} burns {me['dv']:.2f} m/s ({me['g']:.0f} g of fuel)."
    u = by.get("_urgency")
    if u is not None:
        txt += (f" The object is {u['dist'] / 1e3:.1f} km away and arrives in {u['t']:.0f} s, so a safe pass needs about "
                f"{u['need_now']:.2f} m/s now (only {u['need_20']:.2f} m/s with 20 s to spare): the nearer, the harder it burns.")
    if coast["hit"]:
        txt += f" Coasting would have meant a hit ({coast['miss']:.1f} m pass in {coast['t']:.1f} s)."
    elif coast["miss"] < math.inf:
        txt += f" Coasting would have passed at {coast['miss']:.1f} m."
    half = by.get("half the burn")
    if half is not None and not half["safe"]:
        txt += f" Half the burn leaves only {half['miss']:.1f} m."
    cheap = by.get("cheapest safe burn")
    if not me["safe"]:
        txt += f" Even this burn only reaches {me['miss']:.1f} m"
        txt += (f"; a {cheap['dv']:.2f} m/s burn would have been safe." if cheap is not None else ".")
    elif coast["safe"]:
        txt += (f" Coasting was already safe, so it spent {me['g']:.0f} g on extra margin ({me['miss']:.0f} m pass): "
                f"the radar track is uncertain and the reward punishes a hit far more than fuel.")
    elif cheap is not None:
        extra = me["g"] - cheap["g"]
        if extra > 0.5:
            txt += f" The cheapest safe burn was {cheap['dv']:.2f} m/s, so it paid {extra:.0f} g for extra margin ({me['miss']:.0f} m)."
        else:
            txt += f" That is about the cheapest safe burn ({me['miss']:.0f} m pass)."
    return txt


def explain(policy, obs, dv, cfg, fuel_kg, rules=None, with_shap=True):
    """Everything the XAI panel shows for one decision."""
    rows, objs = counterfactual(obs, dv, cfg, fuel_kg)
    urg = urgency(objs)
    out = dict(rows=rows, n_tracked=len(objs), urgency=urg,
               text=sentence(policy.name, rows + ([dict(label="_urgency", **urg)] if urg else []), cfg["sat_radius_m"] + 0.5),
               direction=axis_name(dv), dv=float(np.linalg.norm(dv)))
    if with_shap:
        out["shap_base"], out["shap_value"], out["shap"] = shap(policy, obs)
    if rules is not None:
        out["rule"] = rules.explain(obs, cfg["sensor_range_m"])
    return out
