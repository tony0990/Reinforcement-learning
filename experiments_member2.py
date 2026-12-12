"""Reproducible Member 2 study using Member 3's real baseline and evaluator."""
import argparse
import json
from pathlib import Path
import sys
from dataclasses import asdict

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "orbit_rl_member3_repo_branch"))
from eval import evaluate_many, UnnecessaryCriterion, NeverManoeuvreAgent
from eval import export
from experiments.orbit_env_setup import make_env_factory, rule_based_factory
from env.orbit_env import load_config
from sensing import SensorConfig


class PulseCoastAgent:
    def __init__(self, period=2):
        self.period, self.name = period, "pulse_coast"
    def reset(self, seed=None): self.k = 0
    def act(self, obs, info=None):
        action = np.array([0, 0, 0, 1 if self.k % self.period == 0 else -1], np.float32)
        self.k += 1
        return action


def one_case(config, seeds, name, *, period=2, shield=False, kind=None, sensor=None):
    cfg = load_config(config)
    factory = make_env_factory(config, shield_enabled=shield, sensor_config=sensor)
    agent = ((lambda: rule_based_factory(kind, cfg, pulse_period=period)) if kind else
             (lambda: PulseCoastAgent(period)))
    result = evaluate_many(factory, {name: agent}, seeds, UnnecessaryCriterion(risk_miss=20))
    if not result[name].available:
        raise RuntimeError(result[name].reason)
    return result[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--tuning-episodes", type=int, default=8)
    parser.add_argument("--out", default="results/member2/final_study")
    args = parser.parse_args()
    if args.episodes < 1 or args.tuning_episodes < 1:
        parser.error("Episode counts must be positive")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tune_seeds = list(range(1000, 1000 + args.tuning_episodes))
    test_seeds = list(range(100000, 100000 + args.episodes))
    # Select cadence only on development seeds, then freeze before test runs.
    tuning = {}
    for period in (1, 2, 4):
        result = one_case(ROOT / "configs/attack.yaml", tune_seeds, f"pulse_{period}",
                          period=period, shield=True)
        tuning[period] = result.metrics
        print(f"development period={period}: survival={result.metrics['survival_rate']['value']:.3f}", flush=True)
    selected = max(tuning, key=lambda p: (tuning[p]["survival_rate"]["value"],
                                         tuning[p]["episode_steps"]["mean"],
                                         -tuning[p]["total_dv"]["per_episode"]["mean"],
                                         -tuning[p]["sensor_energy_j"]["mean"]))
    export.save_json(dict(seeds=tune_seeds, selected_pulse_period=selected, candidates=tuning,
                     selection="Survival rate, then mean time survived, then delta-v and energy"), str(out / "tuning.json"))
    all_rows, all_metrics = [], {}
    variants = {
        "coast_sensing": dict(period=selected),
        "shield": dict(period=selected, shield=True),
        "rule_industry": dict(period=selected, kind="industry"),
        "rule_conservative": dict(period=selected, kind="conservative"),
        "rule_industry_shield": dict(period=selected, kind="industry", shield=True),
        "shield_perfect_detection": dict(period=selected, shield=True,
                                         sensor=SensorConfig(reference_probability=1)),
    }
    for scenario in ("easy", "default", "attack"):
        config = ROOT / "configs" / f"{scenario}.yaml"
        results = {}
        for name, settings in variants.items():
            result = one_case(config, test_seeds, name, **settings)
            results[name] = result
            print(f"test {scenario}/{name}: survival={result.metrics['survival_rate']['value']:.3f} "
                  f"dv={result.metrics['total_dv']['per_episode']['mean']:.2f}", flush=True)
        destination = out / scenario
        export.save_all(results, str(destination), dict(scenario=scenario, env=load_config(config),
                        sensor=asdict(SensorConfig()), test_seeds=test_seeds,
                        pulse_period=selected, model="Member2 full covariance + Member3 reward/baseline"))
        all_metrics[scenario] = {n: r.metrics for n, r in results.items()}
        for row in export.summary_rows(results):
            row["scenario"] = scenario
            m = results[row["agent"]].metrics
            row["energy_J_per_ep"] = round(m["sensor_energy_j"]["mean"], 2)
            row["shield_interventions_per_ep"] = round(m["shield_interventions"]["mean"], 2)
            all_rows.append(row)
    export.save_table(all_rows, str(out / "comparison.csv"), str(out / "comparison.md"))
    export.save_json(all_metrics, str(out / "metrics.json"))
    export.save_json(dict(episodes_per_case=args.episodes, cases=len(variants)*3,
                    total_test_episodes=args.episodes*len(variants)*3, selected_pulse_period=selected,
                    tuning_seeds=tune_seeds, test_seeds=test_seeds, sensor=asdict(SensorConfig()),
                    variants=list(variants), limitations=["Motion-dependent threat targeting",
                    "Synthetic radar calibration", "Perfect-ID association", "Linear encounter model",
                    "Perfect detection is an oracle ablation, not a hardware claim"]), str(out / "manifest.json"))
    print(f"Saved completed study to {out}", flush=True)


if __name__ == "__main__":
    main()
