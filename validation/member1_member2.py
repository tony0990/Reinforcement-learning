"""Smoke-check Member 2 on Member 1's three existing scenario configurations."""
import argparse
import json
from pathlib import Path

import numpy as np

from member2 import Member2Env


def run_case(config, seed, steps):
    env = Member2Env(config)
    try:
        obs, info = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        peak_tracks = 0
        for k in range(steps):
            action = np.array([0, 0, 0, 1 if k % 2 == 0 else -1], np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs), "Invalid observation"
            assert np.isfinite(reward), "Nonfinite reward"
            assert info["sensor_energy_j"] == info["pulses"] * env.member2_sensor.config.pulse_energy_j
            peak_tracks = max(peak_tracks, len(env.tracks))
            for track in env.tracks:
                assert track.cov.shape == (6, 6) and np.all(np.isfinite(track.cov))
            if terminated or truncated:
                break
        return dict(config=Path(config).name, seed=seed, steps=env.steps,
                    collision=bool(info["collision"]), peak_tracks=peak_tracks,
                    pulses=info["pulses"], sensor_energy_j=info["sensor_energy_j"],
                    total_dv_mps=env.dv_used, interventions=info["shield_interventions"],
                    api_checks="passed")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", default="results/member2/member1-integration.json")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    root = Path(__file__).resolve().parents[1]
    cases = [run_case(root / "configs" / name, seed, args.steps)
             for name in ("easy.yaml", "default.yaml", "attack.yaml") for seed in args.seeds]
    report = dict(scope="API integration smoke checks; not a survival-rate benchmark", cases=cases)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for case in cases:
        print(f"{case['config']} seed={case['seed']} steps={case['steps']} "
              f"tracks_peak={case['peak_tracks']} collision={case['collision']} API=passed")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
