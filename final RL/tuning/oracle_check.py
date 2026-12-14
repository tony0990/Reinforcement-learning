# tuning/oracle_check.py
"""Sanity check: can a hand-written policy that only uses MissFeatures avoid collisions?

python -m tuning.oracle_check
"""
import numpy as np

from agents.dqn import make_env


def oracle(obs, K, strength_idx=2):
    """Pick the discrete action from the features of the soonest threat that needs dodging."""
    base = 7 + 7 * K
    best, best_t = None, 1e9
    for k in range(K):
        if obs[7 + 7 * k + 6] < 0.5:                      # slot not valid
            continue
        tca, lm, dx, dy, dz, need = obs[base + 6 * k: base + 6 * k + 6]
        if need > 0 and tca * 30 < best_t:
            best, best_t = np.array([dx, dy, dz]), tca * 30
    if best is None:
        return 0                                           # coast
    ax = int(np.argmax(np.abs(best)))
    dir_idx = 2 * ax + (0 if best[ax] > 0 else 1)          # table order: +x, -x, +y, -y, +z, -z
    return 1 + strength_idx * 6 + dir_idx


def run(config="configs/easy.yaml", episodes=50, use_oracle=True, seed=100000):
    env = make_env(config, seed, reward="v1")
    K = env.unwrapped.K
    expected = 7 + 7 * K + 6 * K
    cols, dvs, lens = 0, [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        if ep == 0:
            assert obs.shape[0] == expected, \
                f"features missing: obs dim = {obs.shape[0]}, expected {expected}"
        done, dv = False, 0.0
        while not done:
            a = oracle(obs, K) if use_oracle else 0
            obs, r, term, trunc, info = env.step(a)
            dv += info["dv"]
            done = term or trunc
        cols += int(info["collision"])
        dvs.append(dv)
        lens.append(env.unwrapped.steps)
    print(f"{'oracle' if use_oracle else 'idle'}: collision rate {cols/episodes:.2f} | "
          f"dv {np.mean(dvs):.1f} m/s | ep len {np.mean(lens):.0f}")


if __name__ == "__main__":
    run(use_oracle=False)
    run(use_oracle=True)