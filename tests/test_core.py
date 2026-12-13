import numpy as np

from env.dynamics import burn, cw_stm, mean_motion, swept_miss
from env.orbit_env import OrbitEnv
from render.renderer import H as RH, W as RW   # frame size follows the renderer


def test_cw_rest_stays_and_period_closes():
    n = mean_motion(500e3)
    assert np.allclose(cw_stm(n, 1.0) @ np.zeros(6), 0)
    # a pure cross-track offset oscillates back after one orbit
    T = 2 * np.pi / n
    x = np.array([0, 0, 100.0, 0, 0, 0])
    assert np.allclose(cw_stm(n, T) @ x, x, atol=1e-6)


def test_tsiolkovsky_and_clip():
    dv, left = burn(10.0, 100, 10, 220)
    assert dv == 10.0 and abs(left - (10 - 110 * (1 - np.exp(-10 / (220 * 9.80665))))) < 1e-9
    dv, left = burn(1e6, 100, 10, 220)   # asks more than the tank holds
    assert abs(left) < 1e-9 and 200 < dv < 210


def test_swept_miss_catches_fast_crossing():
    # object jumps from -5 km to +5 km in one step, passing 3 m from the satellite
    assert abs(swept_miss(np.array([-5000, 3.0, 0]), np.array([5000, 3.0, 0])) - 3.0) < 1e-9


def test_env_runs_seeded_and_renders():
    env = OrbitEnv("configs/default.yaml", render_mode="rgb_array")
    o1, _ = env.reset(seed=3)
    assert env.observation_space.contains(o1)
    rewards = []
    for _ in range(50):
        o, r, term, trunc, info = env.step(env.action_space.sample())
        assert set(info) == {"dv", "fuel_left", "min_miss", "collision", "pulses"}
        rewards.append(r)
        if term:
            break
    frame = env.render()
    assert frame.shape == (RH, RW, 3)
    env.close()


def test_collision_renders_explosion():
    from env.interfaces import Threat
    env = OrbitEnv({"threats": {"rate_per_step": 0.0}}, render_mode="rgb_array")
    env.reset(seed=0)
    env.render()
    env.threats.append(Threat(1, "debris", np.array([0, 9000.0, 0]), np.array([0, -9000.0, 0]), 0.3))
    _, _, term, _, info = env.step(np.zeros(4))
    assert term and info["collision"]
    frame = env.render()
    assert frame.shape == (RH, RW, 3) and env._renderer.explosion is not None
    env.close()


def test_attackers_aim_at_the_satellite_not_the_origin():
    from env.orbit_env import load_config
    from threats.generator import ThreatGenerator
    cfg = load_config({"threats": {"attack_fraction": 1.0}})["threats"]
    gen, rng = ThreatGenerator(cfg, 1.0), np.random.default_rng(0)
    sat = np.array([120.0, -60.0, 25.0, 0.2, -0.1, 0.05])     # drifted away from the origin
    for _ in range(200):
        th = gen._one(0.0, rng, sat)
        rel_p, rel_v = th.pos - sat[:3], th.vel - sat[3:]
        tca = -(rel_p @ rel_v) / (rel_v @ rel_v)
        assert abs(tca - cfg["warning_time_s"]) < 0.05
        assert np.linalg.norm(rel_p + rel_v * tca) <= cfg["attack_miss_m"] + 1e-6


def test_attack_hits_idle_satellite_but_a_burn_dodges_it():
    def run(burn_steps):
        env = OrbitEnv({"threats": {"rate_per_step": 0.0, "attack_fraction": 1.0, "meteoroid_fraction": 1.0}})
        env.reset(seed=5)
        env.threats.append(env.generator._one(env.t, env.np_random, env.sat))
        hit = False
        for k in range(14):
            a = np.array([1.0 if k < burn_steps else 0.0, 0, 0, -1])
            hit |= env.step(a)[4]["collision"]
        return hit
    assert run(0) and not run(3)


def test_slow_motion_only_when_impact_unavoidable():
    from render.renderer import impact_unavoidable
    v = np.array([0, -10_000.0, 0])                     # head-on at 10 km/s, passing 2 m off
    at = lambda s: np.array([2.0, 10_000.0 * s, 0])
    assert impact_unavoidable(at(0.5), v, 6.0, 1.0, 1.0)        # half a second out: nothing can save it
    assert not impact_unavoidable(at(5.0), v, 6.0, 1.0, 1.0)    # five seconds out: a burn still dodges
    assert not impact_unavoidable(at(0.5) + [20, 0, 0], v, 6.0, 1.0, 1.0)   # a near miss is not slowed
    assert not impact_unavoidable(-at(0.5), v, 6.0, 1.0, 1.0)   # already gone past


def test_seed_is_reproducible():
    def run():
        env = OrbitEnv()
        env.reset(seed=11)
        a = np.array([0.3, -0.2, 0.1, 1.0])
        return np.stack([env.step(a)[0] for _ in range(100)])
    assert np.array_equal(run(), run())


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
