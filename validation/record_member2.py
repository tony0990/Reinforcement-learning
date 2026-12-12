"""Record a deterministic single-encounter demonstration using Member 1's renderer.

This is a controlled demonstration with guaranteed detection and low sensor
noise, not an attack-scenario performance benchmark.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from env.interfaces import Threat
from member2 import Member2Env
from sensing import SensorConfig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/member2/known_encounter.gif')
    args=parser.parse_args()
    env=Member2Env({'threats':{'rate_per_step':0}},render_mode='rgb_array',
                   sensor_config=SensorConfig(reference_probability=1,position_noise_m=.1,
                                              velocity_noise_mps=.01))
    frames=[]
    try:
        env.reset(seed=3)
        env.threats.append(Threat(1,'debris',np.array([100.,0,0]),np.array([-10.,0,0]),.3))
        for _ in range(12):
            _,_,term,trunc,info=env.step([0,0,0,1])
            frame=env.render()
            frames.append(Image.fromarray(frame).quantize(colors=128))
            if term or trunc:break
        output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
        frames[0].save(output,save_all=True,append_images=frames[1:],duration=400,loop=0)
        print(f'Saved {output}: frames={len(frames)}, collision={info["collision"]}, interventions={info["shield_interventions"]}')
    finally:env.close()


if __name__=='__main__':main()
