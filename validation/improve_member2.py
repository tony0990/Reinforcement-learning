"""Develop and independently evaluate sensing/control improvement profiles."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'orbit_rl_member3_repo_branch'))
from eval.runner import run_episode, AgentResult
from eval.metrics import aggregate, UnnecessaryCriterion
from eval.orbit_env_probe import OrbitEnvProbe
from eval import export
from experiments.orbit_env_setup import base_reward_config
from rewards import OrbitReward
from env.orbit_env import load_config
from member2 import Member2Env
from experiments_member2 import PulseCoastAgent
from sensing import powered_sensor
from safety.preventive import PreventiveController, PreventiveConfig


PROFILES={
 'baseline':dict(period=2,energy=10.,preventive=False),
 'pulse_every_step':dict(period=1,energy=10.,preventive=False),
 'preventive_10J':dict(period=1,energy=10.,preventive=True),
 'power_40J':dict(period=1,energy=40.,preventive=False),
 'preventive_40J':dict(period=1,energy=40.,preventive=True),
 'power_160J':dict(period=1,energy=160.,preventive=False),
 'preventive_160J':dict(period=1,energy=160.,preventive=True),
}


class PositionProbe(OrbitEnvProbe):
    def reset(self,**kwargs):
        self.peak_deviation=0.
        return super().reset(**kwargs)
    def step(self,action):
        result=super().step(action)
        self.peak_deviation=max(self.peak_deviation,float(np.linalg.norm(self.env.sat[:3])))
        return result


def evaluate(scenario, profile, seeds):
    settings=PROFILES[profile]
    cfg=load_config(ROOT/'configs'/f'{scenario}.yaml')
    sensor=powered_sensor(settings['energy'])
    env=PositionProbe(Member2Env(cfg,sensor_config=sensor,reward_fn=OrbitReward(base_reward_config(cfg))))
    agent=(PreventiveController(cfg,PreventiveConfig(pulse_period=settings['period']))
           if settings['preventive'] else PulseCoastAgent(settings['period']))
    agent.name=profile
    records=[];deviations=[]
    try:
        for seed in seeds:
            records.append(run_episode(env,agent,seed,UnnecessaryCriterion(risk_miss=20)))
            deviations.append(env.peak_deviation)
    finally:env.close()
    result=AgentResult(profile,True,records=records,metrics=aggregate(records))
    result.metrics['peak_position_deviation_m']=dict(mean=float(np.mean(deviations)),max=float(max(deviations)))
    return result


def run_profiles(stage,scenarios,profiles,seeds,out):
    full={};rows=[]
    for scenario in scenarios:
        results={}
        for profile in profiles:
            r=evaluate(scenario,profile,seeds);results[profile]=r
            print(f'{stage} {scenario}/{profile}: survival={r.metrics["survival_rate"]["value"]:.3f} '
                  f'dv={r.metrics["total_dv"]["per_episode"]["mean"]:.1f} '
                  f'energy={r.metrics["sensor_energy_j"]["mean"]:.0f} '
                  f'position_max={r.metrics["peak_position_deviation_m"]["max"]:.1f}',flush=True)
        full[scenario]={n:r.metrics for n,r in results.items()}
        export.save_all(results,str(out/stage/scenario),dict(seeds=seeds,profiles={n:PROFILES[n] for n in profiles},
                         sensor_profiles={n:asdict(powered_sensor(PROFILES[n]['energy'])) for n in profiles},
                         env=load_config(ROOT/'configs'/f'{scenario}.yaml'),stage=stage))
        for row in export.summary_rows(results):
            r=results[row['agent']]
            row.update(scenario=scenario,stage=stage,energy_J_per_ep=r.metrics['sensor_energy_j']['mean'],
                       duration_steps_mean=r.metrics['episode_steps']['mean'],
                       energy_J_per_simulated_s=(r.metrics['sensor_energy_j']['mean'] /
                           (r.metrics['episode_steps']['mean'] * load_config(ROOT/'configs'/f'{scenario}.yaml')['dt'])),
                       peak_position_m=r.metrics['peak_position_deviation_m']['max'])
            rows.append(row)
    export.save_json(full,str(out/f'{stage}_metrics.json'))
    export.save_table(rows,str(out/f'{stage}_comparison.csv'),str(out/f'{stage}_comparison.md'))
    return full


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev-episodes',type=int,default=6)
    parser.add_argument('--test-episodes',type=int,default=20)
    parser.add_argument('--stage',choices=('development','test'),default='development')
    parser.add_argument('--profiles',nargs='+',choices=tuple(PROFILES),default=None)
    parser.add_argument('--out',default='results/member2/improvements')
    args=parser.parse_args()
    if args.dev_episodes < 1 or args.test_episodes < 1:
        parser.error('Episode counts must be positive')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    profiles=args.profiles or list(PROFILES)
    seeds=list(range(1100,1100+args.dev_episodes)) if args.stage=='development' else list(range(200000,200000+args.test_episodes))
    run_profiles(args.stage,('default','attack'),profiles,seeds,out)
    print(f'Saved {args.stage} comparison in {out}',flush=True)


if __name__=='__main__':main()
