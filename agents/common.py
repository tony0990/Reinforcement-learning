"""Shared environment factory for the agents and the tuning scripts (Member 5)."""
from env.orbit_env import OrbitEnv, load_config
 
 
def make_orbit_env(config, reward="default"):
    """OrbitEnv with the Week 1 placeholder reward ("default") or Member 3's reward v1 ("v1").
 
    Run from the repo root: v1 is imported from orbit_rl_member3_repo_branch/rewards.
    """
    if reward == "v1":
        from orbit_rl_member3_repo_branch.rewards import make_reward_for_env
        return OrbitEnv(config, reward_fn=make_reward_for_env(load_config(config)))
    return OrbitEnv(config)
 