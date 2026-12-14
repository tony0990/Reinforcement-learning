"""Watch the environment.

python demo.py                     manual control (keys below)
python demo.py --agent random      random baseline
python demo.py --agent idle        never-manoeuvre baseline (pulses every 5 s so you see the threats)
python demo.py --config configs/easy.yaml

python demo.py --config configs/attack.yaml   meteoroid attack: most objects aim straight at you

Manual keys: arrows = along-track / radial burn, W/S = cross-track, Space = sensing pulse,
N (or the on-screen button) = switch day / night, C (or the view button) = change camera view,
R = reset, Esc = quit.
"""
import argparse

import numpy as np
import pygame

from env.orbit_env import OrbitEnv
from render.renderer import events


def manual_action(taps):
    """Keys held now, plus any tapped while the last step was being drawn (so a quick tap is never lost)."""
    held = pygame.key.get_pressed()
    k = lambda key: int(held[key] or key in taps)
    return np.array([k(pygame.K_UP) - k(pygame.K_DOWN), k(pygame.K_RIGHT) - k(pygame.K_LEFT),
                     k(pygame.K_w) - k(pygame.K_s), 1.0 if k(pygame.K_SPACE) else -1.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["manual", "random", "idle"], default="manual")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = OrbitEnv(args.config, render_mode="human")
    env.reset(seed=args.seed)
    env.render()
    while True:
        taps = set()
        for e in events():
            if env._renderer and env._renderer.handle_event(e):
                continue
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                env.close()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                env.reset()
            elif e.type == pygame.KEYDOWN:
                taps.add(e.key)
        if args.agent == "manual":
            a = manual_action(taps)
        elif args.agent == "random":
            a = env.action_space.sample()
        else:
            a = np.array([0, 0, 0, 1.0 if env.steps % 5 == 0 else -1.0])
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            pygame.time.wait(300)   # the renderer already played the explosion
            env.reset()


if __name__ == "__main__":
    main()
