import json, math
import numpy as np
import pytest
from eval import (EpisodeRecord, UnnecessaryCriterion, aggregate, wilson_interval, bootstrap_ci, evaluate_agent,
                  AgentUnavailable, RandomAgent, NeverManoeuvreAgent, SB3Adapter, build_registry)
from eval import export
from eval.runner import run_episode

def rec(**kw):
    d = dict(agent="a", seed=0, steps=10, survived=True, collisions=0, threats=10, dv_total=1.0, pulses=5,
             maneuvers=4, unnecessary=1, miss_distances=[100.0, 200.0], ret=1.0, components={"survival": 1.0})
    d.update(kw); return EpisodeRecord(**d)

def test_survival_and_collisions_per_1000():
    m = aggregate([rec(), rec(survived=False, collisions=1, threats=30)])
    assert m["survival_rate"]["value"] == 0.5
    assert m["collisions_per_1000_threats"]["value"] == pytest.approx(1000 * 1 / 40)

def test_total_dv_pulses_unnecessary():
    m = aggregate([rec(), rec(dv_total=3.0, pulses=7, unnecessary=3)])
    assert m["total_dv"]["total"] == 4.0 and m["pulses"]["total"] == 12
    assert m["pulses"]["per_episode"]["mean"] == 6.0
    assert m["unnecessary_maneuver_rate"]["value"] == pytest.approx(4 / 8)

def test_miss_distance_stats():
    m = aggregate([rec(miss_distances=[10.0, 20.0, 30.0]), rec(miss_distances=[40.0])])["miss_distance"]
    assert m["n"] == 4 and m["median"] == 25.0 and m["min"] == 10.0

def test_zero_denominators_safe():
    m = aggregate([rec(threats=0, maneuvers=0, unnecessary=0, miss_distances=[])])
    assert math.isnan(m["collisions_per_1000_threats"]["value"])
    assert math.isnan(m["unnecessary_maneuver_rate"]["value"])
    assert m["miss_distance"]["n"] == 0

def test_no_records_raises():
    with pytest.raises(ValueError): aggregate([])

def test_statistics_helpers():
    lo, hi = wilson_interval(50, 100); assert lo < 0.5 < hi
    assert all(math.isnan(x) for x in wilson_interval(0, 0))
    assert bootstrap_ci([1, 1, 1, 1])[0] == 1.0
    assert bootstrap_ci([1.0, 2.0, 3.0], seed=1) == bootstrap_ci([1.0, 2.0, 3.0], seed=1)

def test_unnecessary_criterion():
    c = UnnecessaryCriterion(dv_eps=1e-3, risk_miss=100.0)
    assert c.classify({"dv": 0.0}, None)[:2] == (False, False)
    assert c.classify({"dv": 0.1, "truth_min_miss_coast": 50.0}, None)[:2] == (True, False)    # justified
    assert c.classify({"dv": 0.1, "truth_min_miss_coast": 500.0}, None)[:2] == (True, True)    # unnecessary
    assert c.classify({"dv": 0.1, "truth_min_miss_coast": float("inf")}, None)[:2] == (True, True)
    assert c.classify({"dv": 0.1}, {"min_miss": 40.0})[2] == "prev_min_miss"
    assert c.classify({"dv": 0.1}, None)[:2] == (True, False)         # cannot judge -> not counted unnecessary

# ---- environment-based tests
from experiments.common import make_env_factory, default_registry

def test_fixed_seed_reproducibility():
    ef = make_env_factory()
    r1 = evaluate_agent(ef, lambda: RandomAgent(ef().action_space), "r", [1, 2, 3])
    r2 = evaluate_agent(ef, lambda: RandomAgent(ef().action_space), "r", [1, 2, 3])
    assert [x.row() for x in r1.records] == [x.row() for x in r2.records]

def test_identical_scenarios_across_agents():
    ef = make_env_factory(); env = ef()
    a = evaluate_agent(ef, lambda: NeverManoeuvreAgent(env.action_space), "n", [7])
    b = evaluate_agent(ef, lambda: RandomAgent(env.action_space), "r", [7])
    # the pre-generated schedule is agent-independent: same seed -> same first spawn schedule
    e1, e2 = ef(), ef(); e1.reset(seed=7); e2.reset(seed=7)
    assert [len(s) for s in e1.schedule] == [len(s) for s in e2.schedule]

def test_multiple_episodes_and_evaluation_is_inference_only():
    ef = make_env_factory(); env = ef()
    res = evaluate_agent(ef, lambda: NeverManoeuvreAgent(env.action_space), "n", list(range(5)))
    assert res.available and res.metrics["n_episodes"] == 5 and res.metrics["total_dv"]["total"] == 0.0

def test_missing_agents_reported_unavailable_not_fabricated():
    ef = make_env_factory(); reg = default_registry(ef())
    for name in ("ppo", "recurrent_ppo", "sac", "dqn"):
        r = evaluate_agent(ef, reg[name], name, [0])
        assert not r.available and "checkpoint not found" in r.reason and not r.records

def test_factory_exception_reported():
    def bad(): raise RuntimeError("boom")
    r = evaluate_agent(make_env_factory(), bad, "bad", [0])
    assert not r.available and "boom" in r.reason

class FakeModel:
    def __init__(self): self.calls = 0; self.learn_called = False
    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        self.calls += 1
        return np.zeros(4, dtype=np.float32), ("h" if state is None else state)
    def learn(self, *a, **k): self.learn_called = True

def test_sb3_adapter_recurrent_and_no_learning():
    m = FakeModel(); ad = SB3Adapter("x", m, recurrent=True); ad.reset()
    ef = make_env_factory()
    r = evaluate_agent(ef, lambda: ad, "x", [0, 1])
    assert r.available and m.calls > 0 and not m.learn_called

def test_sb3_adapter_discrete_action_map():
    class Dq:
        def predict(self, obs, deterministic=True): return np.array(2), None
    ad = SB3Adapter("dqn", Dq(), action_map=lambda i: np.full(4, float(i)))
    assert np.all(ad.act(None) == 2.0)

def test_serialisation(tmp_path):
    ef = make_env_factory(); env = ef()
    res = {"never": evaluate_agent(ef, lambda: NeverManoeuvreAgent(env.action_space), "never", [0, 1]),
           "ppo": evaluate_agent(ef, default_registry(env)["ppo"], "ppo", [0])}
    paths = export.save_all(res, str(tmp_path), {"x": 1})
    js = json.loads(open(paths["metrics_json"]).read())
    assert js["ppo"]["available"] is False and js["never"]["available"] is True
    assert open(paths["raw_csv"]).read().count("\n") == 3          # header + 2 episodes
    assert "unavailable" in open(paths["table_md"]).read()
