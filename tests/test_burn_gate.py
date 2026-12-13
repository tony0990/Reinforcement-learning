"""Burn gate tests. Run from the repo root:  python -m tests.test_burn_gate"""
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
 
import numpy as np
 
from env.orbit_env import OrbitEnv, load_config
from wrappers.burn_gate import BurnGate, risky_slots
 
CONFIG = "configs/easy.yaml"
 
 
def test_risky_slots_logic():
    rng_m = 800_000.0
    obs = np.zeros(7 + 3 * 7, dtype=np.float32)
    # slot 0: 1 km ahead on x, closing at 7 km/s straight at us -> miss 0 -> risky
    obs[7:14] = [1000 / rng_m, 0, 0, -7.0, 0, 0, 1.0]
    # slot 1: same but passing 500 m to the side -> not risky
    obs[14:21] = [1000 / rng_m, 500 / rng_m, 0, -7.0, 0, 0, 1.0]
    # slot 2: invalid (valid flag 0) -> never risky
    obs[21:28] = [1000 / rng_m, 0, 0, -7.0, 0, 0, 0.0]
    assert list(risky_slots(obs, rng_m)) == [True, False, False]
 
 
def test_no_tracks_no_thrust():
    env = BurnGate(OrbitEnv(load_config(CONFIG)))
    env.reset(seed=0)
    # first step has no pulse yet -> no tracks -> thrust must be removed
    _, _, _, _, info = env.step(np.array([1, 1, 1, -1], dtype=np.float32))
    assert info["dv"] == 0.0 and info["gated"] is True
 
 
def test_gate_cuts_fuel_use():
    def total_dv(wrap):
        env = OrbitEnv(load_config(CONFIG))
        env = BurnGate(env) if wrap else env
        env.reset(seed=3)
        dv, done = 0.0, False
        while not done:
            _, _, term, trunc, info = env.step(np.array([1, -1, 1, -1], dtype=np.float32))
            dv += info["dv"]
            done = term or trunc
        return dv
    assert total_dv(True) < total_dv(False)
 
 
if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
    print("all ok")
 
