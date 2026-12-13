"""Tests for Member 4's modules. Run from the project folder:  python -m tests.test_ppo
The first group needs no torch; the "smoke" tests train for a few hundred steps."""
from dataclasses import asdict

import numpy as np

from env.orbit_env import OrbitEnv
from training.curriculum import CurriculumScheduler, CurriculumWrapper, Stage, load_stages


def test_stage_file_loads_and_scales_with_budget():
    stages, window = load_stages(total_timesteps=1_000_000)
    assert [s.index for s in stages] == list(range(len(stages))) and window > 0
    assert stages[0].auto_pulse and not stages[-1].auto_pulse
    assert stages[-1].max_timesteps is None            # last stage never ends
    small, _ = load_stages(total_timesteps=10_000)
    assert small[0].max_timesteps == stages[0].max_timesteps // 100


def test_wrapper_applies_stage_at_reset_and_restores_base():
    stages, _ = load_stages()
    env = CurriculumWrapper(OrbitEnv(), asdict(stages[0]))
    cfg = env.unwrapped.cfg
    base_rate = cfg["threats"]["rate_per_step"]
    _, info = env.reset(seed=0)
    assert info["stage"] == 0 and cfg["threats"]["rate_per_step"] == 0.01 and cfg["max_steps"] == 300
    env.set_stage(asdict(stages[-1]))
    assert cfg["threats"]["rate_per_step"] == 0.01     # not applied mid-episode
    _, info = env.reset()
    assert info["stage"] == len(stages) - 1
    assert cfg["threats"]["rate_per_step"] == base_rate and cfg["max_steps"] == 600
    assert env.unwrapped.generator.cfg is cfg["threats"]   # generator sees the change


def test_auto_pulse_forces_pulses_only_when_enabled():
    stages, _ = load_stages()
    env = CurriculumWrapper(OrbitEnv(), asdict(stages[0]))
    env.reset(seed=1)
    for _ in range(5):
        info = env.step(np.array([0, 0, 0, -1.0]))[4]
    assert info["pulses"] == 5
    env.set_stage(asdict(stages[-1])); env.reset(seed=1)
    for _ in range(5):
        info = env.step(np.array([0, 0, 0, -1.0]))[4]
    assert info["pulses"] == 0


def test_runtime_forbidden_keys_are_rejected():
    env = CurriculumWrapper(OrbitEnv(), asdict(Stage(name="bad", env={"dt": 2.0})))
    try:
        env.reset(seed=0)
    except ValueError:
        return
    raise AssertionError("changing dt at runtime must fail")


def test_scheduler_promotes_on_survival_or_timeout_and_ignores_old_stage():
    mk = lambda i, **k: Stage(name=str(i), index=i, **k)
    s = CurriculumScheduler([mk(0, min_timesteps=100, max_timesteps=1000, promote_survival=0.8), mk(1)], window=5)
    for _ in range(5):
        s.record(0, True)
    assert not s.maybe_promote(50)                      # good survival but min_timesteps not reached
    assert s.maybe_promote(150) and s.idx == 1          # now it goes
    assert not s.maybe_promote(10**9)                   # last stage never promotes
    s2 = CurriculumScheduler([mk(0, max_timesteps=1000, promote_survival=0.99), mk(1)], window=5)
    for _ in range(5):
        s2.record(0, False)
    assert not s2.maybe_promote(999) and s2.maybe_promote(1000) and "timeout" in s2.last_reason
    s2.record(0, True)                                   # episode from the old stage: ignored
    assert len(s2.results) == 0


# ---- plugging in other members' modules (no torch needed) ----------------------------------------
from env.interfaces import HoldTracker, RangeSensor
from training.components import build_env, describe, find_member3


def _const_reward(prev, action, state, info):
    return 42.0


class _NoisySensor(RangeSensor):
    def __init__(self, range_m):
        super().__init__(range_m)
        self.noise = None

    def set_noise_scale(self, x):
        self.noise = x


class _AttrSensor(RangeSensor):
    noise_scale = None


class _ResettableTracker(HoldTracker):
    resets = 0

    def reset(self):
        type(self).resets += 1
        self.tracks = []


class _HorizonReward:
    def __init__(self):
        self.cfg = type("C", (), {"horizon_t": 600.0})()

    def __call__(self, prev, action, state, info):
        return 0.0


def test_components_plug_reward_sensor_tracker():
    env = build_env("configs/easy.yaml", dict(reward=f"{__name__}:_const_reward",
                                              sensor=f"{__name__}:_NoisySensor", sensor_kwargs={"range_m": 1e5},
                                              tracker=f"{__name__}:_ResettableTracker", tracker_kwargs={"dt": 1.0}))
    env.reset(seed=0)
    assert env.step(np.zeros(4))[1] == 42.0
    assert isinstance(env.sensor, _NoisySensor) and env.sensor.range_m == 1e5
    assert "default_reward" not in " ".join(describe(env))


def test_describe_warns_about_stubs():
    msg = " ".join(describe(OrbitEnv()))
    assert "placeholder default_reward" in msg and "no effect" in msg


def test_curriculum_sets_sensor_noise_by_method_or_attribute():
    stages, _ = load_stages()
    medium = asdict(stages[2])
    for comp, read in [(dict(sensor=f"{__name__}:_NoisySensor", sensor_kwargs={"range_m": 1e5}), lambda s: s.noise),
                       (dict(sensor=f"{__name__}:_AttrSensor", sensor_kwargs={"range_m": 1e5}), lambda s: s.noise_scale)]:
        env = CurriculumWrapper(build_env(None, comp), medium)
        env.reset(seed=0)
        assert read(env.unwrapped.sensor) == medium["sensor_noise"] == 0.5


def test_reward_horizon_follows_stage_max_steps():
    import sys, types
    mod = types.ModuleType("_hz"); mod._HorizonReward = _HorizonReward; sys.modules["_hz"] = mod
    stages, _ = load_stages()
    env = CurriculumWrapper(build_env(None, dict(reward="_hz:_HorizonReward")), asdict(stages[0]))
    env.reset(seed=0)
    assert env.unwrapped.reward_fn.cfg.horizon_t == 300.0       # warmup stage: max_steps 300
    env.set_stage(asdict(stages[-1])); env.reset()
    assert env.unwrapped.reward_fn.cfg.horizon_t == 600.0


def test_tracker_is_reset_every_episode():
    _ResettableTracker.resets = 0
    env = CurriculumWrapper(build_env(None, dict(tracker=f"{__name__}:_ResettableTracker", tracker_kwargs={"dt": 1.0})))
    env.reset(seed=0); env.reset()
    assert _ResettableTracker.resets == 2


def test_member3_reward_integration():
    """Real OrbitReward through the real OrbitEnv, incl. the curriculum's max_steps changes."""
    find_member3()
    env = build_env("configs/default.yaml", dict(reward="member3"))
    assert type(env.reward_fn).__name__ == "OrbitReward"
    assert env.reward_fn.cfg.pos_key == "sat" and env.reward_fn.cfg.pulse_source == "action"
    env.reset(seed=0)
    assert np.all(np.isfinite([env.step(env.action_space.sample())[1] for _ in range(30)]))

    # warm-up stage ends at 300 steps: the horizon bonus must still be paid (horizon follows the stage)
    stages, _ = load_stages()
    wrapped = CurriculumWrapper(build_env("configs/default.yaml", dict(reward="member3")), asdict(stages[0]))
    bonus = wrapped.unwrapped.reward_fn.cfg.w_terminal_survival
    for seed in range(20):                                   # an idle episode that survives to the horizon
        wrapped.reset(seed=seed)
        done = False
        while not done:
            _, r, term, trunc, _ = wrapped.step(np.array([0, 0, 0, -1.0]))
            done = term or trunc
        if trunc and not term:
            assert r >= bonus, f"terminal survival bonus missing (last reward {r})"
            return
    raise AssertionError("no idle episode survived 300 steps in 20 seeds; cannot check the horizon bonus")


class _BadTracker(HoldTracker):          # no reset(): would leak tracks between episodes
    pass


class _BadShield:
    def filter(self, state, action):
        return action[:3]                # wrong shape


def _nan_reward(prev, action, state, info):
    return float("nan")


def test_contract_checker_catches_bad_components():
    from training import check_components as cc
    rep = cc.Report(verbose=False)
    cc.check_reward(build_env("configs/easy.yaml", dict(reward=f"{__name__}:_nan_reward")), rep)
    env = build_env("configs/easy.yaml", dict(tracker=f"{__name__}:_BadTracker", tracker_kwargs={"dt": 1.0},
                                              shield=f"{__name__}:_BadShield"))
    cc.check_tracker(env, rep); cc.check_shield(env, rep)
    failed = " | ".join(r[1] for r in rep.failed)
    assert "finite every step" in failed and "reset()" in failed and "filter(state, action)" in failed, failed


def test_contract_checker_passes_member3_and_stubs():
    from training import check_components as cc
    find_member3()
    assert cc.main(["--reward", "member3"]) == 0


def test_member3_is_the_default_and_placeholder_is_opt_in():
    import training.train as tr
    assert tr.parse([]).reward == "member3"
    msg = " ".join(describe(build_env(None, dict(reward="placeholder"))))
    assert "placeholder default_reward" in msg


def test_load_agent_roundtrip_best_and_final_for_both_algos():
    import tempfile
    from pathlib import Path

    from training.loading import load_agent
    from training.train import main as train_main
    find_member3()
    with tempfile.TemporaryDirectory() as out:
        for algo in ("ppo", "rppo"):
            train_main(["--algo", algo, "--config", "configs/easy.yaml", "--eval-config", "configs/easy.yaml",
                        "--no-curriculum", "--total-timesteps", "600", "--n-envs", "2", "--eval-freq", "300",
                        "--eval-episodes", "2", "--device", "cpu", "--out", out, "--run-name", algo])
            run = Path(out) / algo
            for which in ("final", "best"):
                agent = load_agent(run, which)
                assert agent.env.obs_rms.count > 100, "normalisation stats were not loaded"
                raw = OrbitEnv("configs/easy.yaml").reset(seed=0)[0]
                action, _ = agent.act(raw)
                assert action.shape == (4,) and np.all(np.isfinite(action)) and np.all(np.abs(action) <= 1.0 + 1e-6)
            (run / "best_vecnormalize.pkl").unlink()
            try:
                load_agent(run, "best")
            except FileNotFoundError:
                continue
            raise AssertionError("a model without its normalisation stats must not load")


def _obs_with_threat(miss_m, t_s=8.0, speed=10_000.0, range_m=800_000.0):
    obs = np.zeros(63, np.float32)
    obs[7:14] = [miss_m / range_m, speed * t_s / range_m, 0, 0, -speed / 1e3, 0, 1]
    return obs


def test_burn_gate_needs_a_dangerous_tracked_threat():
    from training.dodge import gate_action
    a = np.array([1.0, -1.0, 0.5, 1.0])
    assert np.array_equal(gate_action(a, np.zeros(63), 8e5), [0, 0, 0, 1])          # nothing tracked
    assert np.array_equal(gate_action(a, _obs_with_threat(500.0), 8e5), [0, 0, 0, 1])   # passes far away
    assert np.allclose(gate_action(a, _obs_with_threat(3.0), 8e5), a)               # on a collision course
    assert np.array_equal(gate_action(a, _obs_with_threat(3.0, t_s=-1.0), 8e5), [0, 0, 0, 1])  # already past


def test_threat_features_read_miss_and_time():
    from training.dodge import add_features
    out = add_features(_obs_with_threat(25.0, t_s=10.0), 8e5)
    assert out.shape == (103,) and np.allclose(out[63:68], [0.5, 0, 0, 0.5, 1.0], atol=1e-2)


def test_gated_env_cannot_burn_blind():
    from training.envs import build_eval_env
    env = build_eval_env("configs/default.yaml", dict(burn_gate=True, threat_features=True), normalize=False)
    env.seed(0)
    assert env.reset().shape == (1, 103)
    for _ in range(20):
        _, _, _, infos = env.step(np.array([[1.0, 1.0, 1.0, -1.0]]))   # full thrust, never pulses
        assert infos[0]["dv"] == 0.0


def _smoke(algo):
    from stable_baselines3.common.callbacks import CallbackList

    from agents.ppo import make_ppo
    from agents.ppo_recurrent import make_recurrent_ppo
    from training.callbacks import CurriculumCallback, PeriodicEvalCallback
    from training.envs import build_eval_env, build_vec_env
    stages, w = load_stages(total_timesteps=1024)
    venv = build_vec_env("configs/easy.yaml", 2, 0, initial_stage=asdict(stages[0]))
    ev = build_eval_env("configs/easy.yaml")
    kw = dict(n_steps=64, batch_size=64, n_epochs=1)
    model = (make_ppo if algo == "ppo" else make_recurrent_ppo)(venv, seed=0, device="cpu", **kw)
    model.learn(1024, callback=CallbackList([PeriodicEvalCallback(ev, 512, 2),
                                             CurriculumCallback(CurriculumScheduler(stages, 3))]))
    obs = venv.reset()
    act, _ = model.predict(obs, deterministic=True)
    assert act.shape == (2, 4)


def test_smoke_ppo():
    _smoke("ppo")


def test_smoke_recurrent_ppo():
    _smoke("rppo")


if __name__ == "__main__":
    import sys
    import traceback
    failed = []
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok  ", name)
            except Exception:
                failed.append(name)
                print("FAIL", name)
                traceback.print_exc()
    print(f"\n{len(failed)} failed: {failed}" if failed else "\nall tests passed")
    sys.exit(1 if failed else 0)
