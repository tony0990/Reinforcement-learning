"""Shared environment factory for the agents and the tuning scripts (Member 5)."""
from env.orbit_env import OrbitEnv, load_config
from wrappers.burn_gate import BurnGate
from wrappers.fuel_limit import FuelLimit
from wrappers.miss_features import MissFeatures
 
 
def make_orbit_env(config, reward="default", features=True, fuel_limit=True, gate=False):
    if reward == "v1":
        from orbit_rl_member3_repo_branch.rewards import make_reward_for_env
        env = OrbitEnv(config, reward_fn=make_reward_for_env(load_config(config)))
    else:
        env = OrbitEnv(config)
    if fuel_limit:
        env = FuelLimit(env)
    if gate:
        env = BurnGate(env)        
    if features:
        env = MissFeatures(env)
    return env
 
