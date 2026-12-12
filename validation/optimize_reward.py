"""Select by fixed Member 3 return on development seeds, then freeze and test."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from validation.improve_member2 import ROOT, PositionProbe, PulseCoastAgent
from eval import export
from eval.runner import run_episode, AgentResult
from eval.metrics import aggregate, UnnecessaryCriterion, bootstrap_ci
from experiments.orbit_env_setup import base_reward_config
from rewards import OrbitReward
from env.orbit_env import load_config
from member2 import Member2Env
from sensing import SensorConfig, powered_sensor
from safety.slot_control import SlotController, SlotConfig
from sensing.adaptive import AdaptiveEnergyPolicy


PROFILES={
    'baseline':dict(energy=10.,period=2,controller='coast'),
    'frequent_10J':dict(energy=10.,period=1,controller='coast'),
    'slot_10J':dict(energy=10.,period=1,controller='slot'),
    'balanced_80J':dict(energy=80.,period=1,controller='coast'),
    'slot_80J':dict(energy=80.,period=1,controller='slot'),
    'adaptive_80J':dict(energy=10.,period=1,controller='coast',adaptive_high=80.),
    'adaptive_slot_80J':dict(energy=10.,period=1,controller='slot',adaptive_high=80.),
    'constant_160J':dict(energy=160.,period=1,controller='coast'),
    'efficient_10J':dict(energy=10.,period=2,controller='coast',efficient=True),
    'efficient_frequent_10J':dict(energy=10.,period=1,controller='coast',efficient=True),
}


def evaluate(scenario,name,seeds):
    cfg=load_config(ROOT/'configs'/f'{scenario}.yaml')
    p=PROFILES[name]
    sensor=powered_sensor(p['energy'],SensorConfig(range_m=cfg['sensor_range_m']))
    reward_cfg=base_reward_config(cfg)
    policy=AdaptiveEnergyPolicy(high_energy_j=p['adaptive_high']) if 'adaptive_high' in p else None
    env=PositionProbe(Member2Env(cfg,sensor_config=sensor,reward_fn=OrbitReward(reward_cfg),
                                sensor_energy_policy=policy,efficient_shield=p.get('efficient',False)))
    agent=(SlotController(cfg,SlotConfig(pulse_period=p['period'])) if p['controller']=='slot'
           else PulseCoastAgent(p['period']))
    agent.name=name
    records=[];offsets=[]
    try:
        for seed in seeds:
            records.append(run_episode(env,agent,seed,UnnecessaryCriterion(risk_miss=20)))
            offsets.append(env.peak_deviation)
    finally:
        env.close()
    result=AgentResult(name,True,records=records,metrics=aggregate(records))
    result.metrics['return']['ci95_mean']=bootstrap_ci([r.ret for r in records])
    result.metrics['maximum_position_offset_m']=max(offsets)
    return result


def run(stage,scenario,profiles,seeds,out):
    results={}
    for name in profiles:
        result=evaluate(scenario,name,seeds);results[name]=result
        m=result.metrics
        print(f'{stage} {scenario}/{name}: return={m["return"]["mean"]:.2f} '
              f'completed={m["survival_rate"]["n_survived"]}/{len(seeds)} '
              f'duration={m["episode_steps"]["mean"]:.1f} '
              f'dv={m["total_dv"]["per_episode"]["mean"]:.1f}',flush=True)
        # Incremental checkpoint, including raw rows, to preserve long runs.
        export.save_all(results,str(out/stage/scenario),dict(stage=stage,scenario=scenario,
                         seeds=seeds,profiles={n:PROFILES[n] for n in profiles},
                         reward=base_reward_config(ROOT/'configs'/f'{scenario}.yaml').to_dict(),
                         env=load_config(ROOT/'configs'/f'{scenario}.yaml'),
                         selection_objective='Fixed undiscounted episode reward; inspect survival and duration'))
    rows=export.summary_rows(results)
    for row in rows:
        m=results[row['agent']].metrics
        row.update(mean_reward=m['return']['mean'],reward_ci95=m['return']['ci95_mean'],
                   mean_duration=m['episode_steps']['mean'],energy_J=m['sensor_energy_j']['mean'],
                   max_position_offset_m=m['maximum_position_offset_m'])
        row.update({f'reward_{k}':v for k,v in m['reward_components_mean_per_episode'].items()})
    export.save_table(rows,str(out/stage/scenario/'reward_comparison.csv'),
                     str(out/stage/scenario/'reward_comparison.md'))


def summarize_saved(stage,scenario,out):
    """Rebuild summaries from saved raw evidence, without rerunning episodes."""
    folder=out/stage/scenario
    payload=json.loads((folder/'metrics.json').read_text())
    with (folder/'raw_episodes.csv').open(newline='') as f:
        raw=list(csv.DictReader(f))
    results={n:AgentResult(n,True,metrics=data['metrics']) for n,data in payload.items()}
    rows=export.summary_rows(results)
    for row in rows:
        m=results[row['agent']].metrics
        interval=bootstrap_ci([float(r['ret']) for r in raw if r['agent']==row['agent']])
        m['return']['ci95_mean']=interval
        row.update(mean_reward=m['return']['mean'],reward_ci95=interval,
                   mean_duration=m['episode_steps']['mean'],energy_J=m['sensor_energy_j']['mean'],
                   max_position_offset_m=m['maximum_position_offset_m'])
        row.update({f'reward_{k}':v for k,v in m['reward_components_mean_per_episode'].items()})
    export.save_json(payload,str(folder/'metrics.json'))
    export.save_table(rows,str(folder/'reward_comparison.csv'),str(folder/'reward_comparison.md'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('development','test'),default='development')
    parser.add_argument('--scenario',choices=('default','attack'),required=True)
    parser.add_argument('--profiles',nargs='+',choices=tuple(PROFILES),default=list(PROFILES))
    parser.add_argument('--episodes',type=int,default=None)
    parser.add_argument('--out',default='results/member2/reward_optimization')
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    n=(6 if args.stage=='development' else 20) if args.episodes is None else args.episodes
    first=1200 if args.stage=='development' else 300000
    if n<=0:parser.error('Episode count must be positive')
    if args.summary_only:
        summarize_saved(args.stage,args.scenario,Path(args.out))
    else:
        run(args.stage,args.scenario,args.profiles,list(range(first,first+n)),Path(args.out))


if __name__=='__main__':main()
