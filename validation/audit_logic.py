"""Independent logic checks and collision traces, beyond the normal test suite."""
import argparse
import json
from pathlib import Path

import numpy as np

from env.dynamics import cw_stm, swept_miss
from env.interfaces import Threat, Track
from member2 import Member2Env
from safety import CollisionPredictor, SafetyShield, gaussian_disk_probability
from sensing import SensorConfig


def trace_case(config, seed, *, shield=True, perfect=False, known=False):
    sensor = SensorConfig(reference_probability=1, position_noise_m=.1,
                          velocity_noise_mps=.01) if perfect else None
    env = Member2Env(config, shield_enabled=shield, sensor_config=sensor)
    first_detection, recent = {}, []
    original_scan = env.sensor.scan
    def scan(sat, threats, rng):
        detections = original_scan(sat, threats, rng)
        truth = {t.id: t for t in threats}
        for det in detections:
            if det.threat_id not in first_detection:
                t = truth[det.threat_id]
                p, v = t.pos-sat[:3], t.vel-sat[3:]
                vv = float(v@v)
                first_detection[det.threat_id] = dict(time=env.t,
                    nominal_tca_s=-float(p@v)/vv if vv else None)
        return detections
    env.sensor.scan = scan
    try:
        env.reset(seed=seed)
        if known:
            env.threats.append(Threat(1,'debris',np.array([100.,0,0]),np.array([-10.,0,0]),.3))
        for k in range(env.cfg['max_steps']):
            old_sat = env.sat.copy()
            old_threats = [(t.id,t.pos.copy(),t.vel.copy(),t.radius) for t in env.threats]
            old_tracks = {t.id:t for t in env.tracks}
            _, _, term, trunc, info = env.step([0,0,0,1 if k%2==0 else -1])
            recent.append(dict(step=env.steps,action=env.last_action.tolist(),
                                status=info['shield_status'],risk_before=info['shield_risk_before'],
                                risk_after=info['shield_risk_after'],fuel_kg=env.fuel))
            if len(recent)>6:recent.pop(0)
            if info['collision']:
                collisions=[]
                for ident,pos,vel,radius in old_threats:
                    miss=swept_miss(pos-old_sat[:3],pos+vel*env.dt-env.sat[:3])
                    if miss < env.cfg['sat_radius_m']+radius:
                        estimate=None
                        if ident in old_tracks:
                            tr=old_tracks[ident]
                            dv=env.last_dv
                            pred=env.collision_predictor.assess(tr.pos-old_sat[:3],tr.vel-old_sat[3:]-dv,
                                                               covariance=tr.cov)
                            estimate=dict(tca_s=pred.tca,miss_m=pred.miss_distance,
                                          pc=pred.collision_probability,
                                          position_error_m=float(np.linalg.norm(tr.pos-pos)))
                        collisions.append(dict(id=ident,true_swept_miss_m=miss,
                            detected_at=first_detection.get(ident),tracked_before=ident in old_tracks,
                            final_estimate=estimate))
                return dict(config=str(config),seed=seed,collision=True,steps=env.steps,
                            colliders=collisions,last_steps=recent)
            if term or trunc:
                return dict(config=str(config),seed=seed,collision=False,steps=env.steps,
                            interventions=info['shield_interventions'],dv_mps=env.dv_used)
    finally:env.close()


def independent_pc_check():
    mean=np.array([2.0,-1.5]);cov=np.array([[9.,2.],[2.,4.]])
    radius=2.
    rng=np.random.default_rng(31415)
    samples=rng.multivariate_normal(mean,cov,300000)
    empirical=float(np.mean(np.sum(samples*samples,axis=1)<=radius*radius))
    calculated=gaussian_disk_probability(mean,cov,radius)
    se=float(np.sqrt(empirical*(1-empirical)/len(samples)))
    assert abs(empirical-calculated)<4*se
    return dict(n=len(samples),calculated=calculated,monte_carlo=empirical,standard_error=se)


def cw_counterexample():
    env=Member2Env({'threats':{'rate_per_step':0}},shield_enabled=False)
    try:
        env.reset(seed=1)
        env.sat=np.array([0.,0,0,0,100.,0])
        sat=env.sat.copy();p=np.array([7.,101000.,0]);v=np.array([0.,-10000.,0])
        track=Track(1,p.copy(),v.copy(),np.diag([.01]*3+[.0001]*3))
        shield=SafetyShield()
        action=shield.filter(dict(sat=sat,fuel=10.,tracks=[track]),[0,0,0,-1])
        prediction=shield.predictor.assess(p-sat[:3],v-sat[3:],covariance=track.cov)
        best=float('inf')
        for i in range(10):
            a=cw_stm(env.n,i)@sat;b=cw_stm(env.n,i+1)@sat
            best=min(best,swept_miss(p+v*i-a[:3],p+v*(i+1)-b[:3]))
        guarded=SafetyShield(orbital_mean_motion=env.n,dt=env.dt)
        corrected=guarded.filter(dict(sat=sat,fuel=10.,tracks=[track]),[0,0,0,-1])
        after=sat.copy();after[3:]+=corrected[:3]
        corrected_miss=float('inf')
        for i in range(10):
            a=cw_stm(env.n,i)@after;b=cw_stm(env.n,i+1)@after
            corrected_miss=min(corrected_miss,swept_miss(p+v*i-a[:3],p+v*(i+1)-b[:3]))
        assert corrected_miss > guarded.predictor.radius
        return dict(linear_only_status=shield.last_status,linear_only_action=action.tolist(),
                    guarded_status=guarded.last_status,guarded_action=corrected.tolist(),
                    guarded_actual_cw_miss_m=corrected_miss,
                    linear_predicted_miss_m=prediction.miss_distance,
                    actual_cw_coasting_miss_m=best,
                    unmodified_coasting_collision=best<5.3,
                    guarded_nominal_collision=corrected_miss<5.3,
                    scope='Counterexample to treating linear-model safe as a guarantee under CW dynamics')
    finally:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/member2/logic_audit.json')
    args=parser.parse_args()
    result=dict(probability_check=independent_pc_check(),cw_model_check=cw_counterexample(),cases=[])
    result['cases'].append(trace_case({'max_steps':12,'threats':{'rate_per_step':0}},3,
                                     shield=False,perfect=True,known=True))
    result['cases'].append(trace_case({'max_steps':12,'threats':{'rate_per_step':0}},3,
                                     shield=True,perfect=True,known=True))
    for config,seed in [('configs/easy.yaml',100000),('configs/default.yaml',100002),
                        ('configs/default.yaml',100003),('configs/attack.yaml',100000)]:
        result['cases'].append(trace_case(config,seed))
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
