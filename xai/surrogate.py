"""Rule extraction: distil each agent into a shallow decision tree (a global, readable surrogate).

Outside danger every agent coasts (the burn gate: no tracked object passing within 50 m in 20 s).
Inside danger the agent chooses how hard to burn, and that is what differs between techniques. So the
agent is run on the fleet environment, every gate-open situation is described by five readable
features and labelled with the burn size the agent chose, and a depth-3 regression tree is fitted.
Its fidelity (R^2 and mean error against the agent on held-out situations) says how far the rules
can be trusted. Training needs scikit-learn; using the rules needs only numpy:
the tree is stored as plain arrays in models/policies/<algo>_rules.json.

    python -m xai.surrogate              every exported policy
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from xai.explain import HEAD, K, SLOT

FEATURES = ["predicted miss (m)", "time to impact (s)", "closing speed (km/s)", "objects inside 50 m", "fuel left (%)"]
SHORT = ["miss", "time to impact", "closing speed", "close objects", "fuel"]
UNITS = ["m", "s", "km/s", "", "%"]


def features(obs, range_m, horizon=30.0):
    """Five readable numbers about the most dangerous tracked object."""
    miss, tca, speed, close = 5000.0, horizon, 0.0, 0
    for k in range(K):
        s = obs[HEAD + SLOT * k: HEAD + SLOT * (k + 1)]
        if s[6] < 0.5:
            continue
        p, v = np.asarray(s[0:3], float) * range_m, np.asarray(s[3:6], float) * 1e3
        vv = float(v @ v)
        if vv < 1e-9 or p @ v >= 0:
            continue
        t = -float(p @ v) / vv
        if t > horizon:
            continue
        m = float(np.linalg.norm(p + v * t))
        close += m < 50
        if m < miss:
            miss, tca, speed = m, t, math.sqrt(vv) / 1e3
    return np.array([min(miss, 5000.0), tca, speed, close, 100.0 * float(obs[6])])


class Rules:
    """A fitted tree as arrays; explain() returns the rule that fires for one observation."""

    def __init__(self, d):
        self.d = d
        self.feature, self.threshold = d["feature"], d["threshold"]
        self.left, self.right, self.value = d["left"], d["right"], d["value"]
        self.fidelity = d["fidelity"]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def _merge(bounds):
        """{feature: [low, high]} -> readable conditions, one per feature."""
        out = []
        for f, (lo, hi) in sorted(bounds.items()):
            unit = (" " + UNITS[f]) if UNITS[f] else ""
            if f == 3:                                            # a count: use whole numbers
                lo_i = None if lo is None else int(math.floor(lo)) + 1
                hi_i = None if hi is None else int(math.floor(hi))
                if lo_i is not None and hi_i is not None:
                    out.append(f"{SHORT[f]} = {lo_i}" if lo_i == hi_i else f"{lo_i} <= {SHORT[f]} <= {hi_i}")
                elif hi_i is not None:
                    out.append(f"{SHORT[f]} = 0" if hi_i == 0 else f"{SHORT[f]} <= {hi_i}")
                else:
                    out.append(f"{SHORT[f]} >= {lo_i}")
            elif lo is not None and hi is not None:
                out.append(f"{lo:.1f} < {SHORT[f]} <= {hi:.1f}{unit}")
            elif hi is not None:
                out.append(f"{SHORT[f]} <= {hi:.1f}{unit}")
            else:
                out.append(f"{SHORT[f]} > {lo:.1f}{unit}")
        return out

    def path(self, x):
        node, bounds = 0, {}
        while self.left[node] != -1:
            f, thr = self.feature[node], self.threshold[node]
            lo, hi = bounds.get(f, [None, None])
            if x[f] <= thr:
                hi = thr if hi is None else min(hi, thr)
                node = self.left[node]
            else:
                lo = thr if lo is None else max(lo, thr)
                node = self.right[node]
            bounds[f] = [lo, hi]
        return node, self._merge(bounds)

    @staticmethod
    def _then(v):
        return "coast" if v < 0.02 else f"burn about {v:.2f} m/s"

    def explain(self, obs, range_m):
        from wrappers.burn_gate import risky_slots
        x = features(obs, range_m)
        if not risky_slots(obs[:HEAD + SLOT * K], range_m).any():
            return dict(text="IF nothing tracked passes within 50 m in 20 s THEN coast (burn gate)",
                        fidelity=1.0, verdict="coast", features=x.tolist(), gate=True)
        node, conds = self.path(x)
        v = self.value[node]
        return dict(text=f"IF {' AND '.join(conds) or 'in danger'} THEN {self._then(v)}",
                    fidelity=self.fidelity, verdict=self._then(v), features=x.tolist(), gate=False)

    def all_rules(self):
        out = []

        def walk(node, bounds):
            if self.left[node] == -1:
                v = self.value[node]
                conds = self._merge(bounds)
                out.append(dict(text=f"IF {' AND '.join(conds) or 'in danger'} THEN {self._then(v)}",
                                dv=v, n=self.d["n"][node]))
                return
            f, thr = self.feature[node], self.threshold[node]
            lo, hi = bounds.get(f, [None, None])
            walk(self.left[node], {**bounds, f: [lo, thr if hi is None else min(hi, thr)]})
            walk(self.right[node], {**bounds, f: [thr if lo is None else max(lo, thr), hi]})
        walk(0, {})
        return out


def collect(algo, steps=60_000, seed=77):
    from agents.runtime import load_policy
    from fleet.common import make_env
    from wrappers.burn_gate import risky_slots
    pol = load_policy(algo)
    env = make_env(pol.kind, seed=seed)
    rng_m = env.unwrapped.cfg["sensor_range_m"]
    obs, _ = env.reset(seed=seed)
    X, y = [], []
    for _ in range(steps):
        a = pol.act(obs)
        dv = float(np.linalg.norm(pol.dv_batch(obs[None])[0]))
        if risky_slots(obs[:HEAD + SLOT * K], rng_m).any():      # gate open: a real decision
            X.append(features(obs, rng_m))
            y.append(dv)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset()
            pol.reset()
    return np.array(X), np.array(y)


def fit(algo, out_dir=None, depth=3):
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeRegressor
    from agents.runtime import POLICY_DIR
    X, y = collect(algo)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=40, random_state=0).fit(Xtr, ytr)
    t = tree.tree_
    pred = tree.predict(Xte)
    d = dict(algo=algo, feature=t.feature.tolist(), threshold=t.threshold.tolist(),
             left=t.children_left.tolist(), right=t.children_right.tolist(),
             value=[float(v[0][0]) for v in t.value], n=t.n_node_samples.tolist(),
             fidelity=float(tree.score(Xte, yte)), mae=float(np.mean(np.abs(pred - yte))), samples=int(len(y)),
             mean_burn=float(y.mean()), features=FEATURES)
    path = Path(out_dir or POLICY_DIR) / f"{algo}_rules.json"
    path.write_text(json.dumps(d, indent=1))
    return Rules(d)


if __name__ == "__main__":
    from agents.runtime import available
    for a in available():
        r = fit(a)
        print(f"{a:10s} R2 {r.fidelity:.2f}  mean error {r.d['mae']:.3f} m/s  ({r.d['samples']} decisions)")
        for rule in r.all_rules():
            print(f"   {rule['text']}   (n {rule['n']})")
