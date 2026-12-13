"""Recording and replay (Member 1 deliverable).

VideoRecorder        frames of any pygame surface -> .mp4 (OpenCV) or .gif (Pillow)
TrajectoryRecorder   gym wrapper that saves everything the renderer needs, every step, to a .pkl
replay()             re-renders a saved trajectory in the normal 3D view, optionally to a video

    python -m render.recorder --record runs/episode.pkl --agent ppo --config configs/fleet.yaml
    python -m render.recorder --replay runs/episode.pkl --video runs/episode.mp4
"""
from __future__ import annotations

import argparse
import copy
import pickle
from pathlib import Path

import numpy as np


class VideoRecorder:
    def __init__(self, path, fps=32, gif_every=2, gif_width=760):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps, self.gif_every, self.gif_width = fps, gif_every, gif_width
        self.writer, self.frames, self.n = None, [], 0

    def add(self, surface):
        import pygame
        self.n += 1
        if self.path.suffix.lower() == ".gif":
            if self.n % self.gif_every:
                return
            from PIL import Image
            img = Image.frombytes("RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB"))
            h = round(img.height * self.gif_width / img.width)
            self.frames.append(img.resize((self.gif_width, h)).quantize(colors=192))
            return
        import cv2
        arr = np.frombuffer(pygame.image.tobytes(surface, "RGB"), np.uint8).reshape(surface.get_height(), surface.get_width(), 3)
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                          (surface.get_width(), surface.get_height()))
        self.writer.write(arr[:, :, ::-1])

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.frames:
            self.frames[0].save(self.path, save_all=True, append_images=self.frames[1:],
                                duration=int(1000 * self.gif_every / self.fps), loop=0)
        return self.path


FIELDS = ("sat", "fuel", "steps", "t", "dv_used", "pulses", "pulse_step", "collided", "last_action", "last_dv",
          "last_reward", "total_reward")


def snapshot(env):
    u = env.unwrapped
    snap = {k: copy.deepcopy(getattr(u, k)) for k in FIELDS}
    snap["threats"] = [copy.deepcopy(th) for th in u.threats]
    snap["tracks"] = [copy.deepcopy(tr) for tr in u.tracks]
    return snap


try:
    import gymnasium as gym

    class TrajectoryRecorder(gym.Wrapper):
        """Saves one snapshot per step; call save(path) at the end of the episode."""

        def __init__(self, env):
            super().__init__(env)
            self.frames = []

        def reset(self, **kw):
            out = self.env.reset(**kw)
            self.frames = [snapshot(self.env)]
            return out

        def step(self, action):
            out = self.env.step(action)
            self.frames.append(snapshot(self.env))
            return out

        def save(self, path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(dict(cfg=self.env.unwrapped.cfg, frames=self.frames), f)
            return path
except ImportError:          # pragma: no cover
    pass


class ReplayEnv:
    """Looks like OrbitEnv to the renderer, but plays back saved snapshots."""

    def __init__(self, data):
        self.cfg, self.frames = data["cfg"], data["frames"]
        self.dt = self.cfg["dt"]
        self.load(0)

    def load(self, k):
        for key, v in self.frames[k].items():
            setattr(self, key, copy.deepcopy(v))


def replay(path, video=None, fps_limit=True):
    import pygame
    from render.renderer import Renderer
    with open(path, "rb") as f:
        data = pickle.load(f)
    env = ReplayEnv(data)
    r = Renderer(env)
    rec = VideoRecorder(video) if video else None
    if rec:                                                   # record every frame the renderer shows
        show = r._show

        def _show():
            show()
            rec.add(r.window)
        r._show = _show
    r.render("human")
    k, quit_ = 1, False
    while k < len(env.frames) and not quit_:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                quit_ = True
            else:
                r.handle_event(e)
        env.load(k)
        r.render("human")
        k += 1
    if rec:
        print("saved", rec.close())
    pygame.quit()


def record_episode(path, agent="ppo", config=None, seed=0, max_steps=None):
    """Run one episode of a trained agent (numpy runtime) and save its trajectory."""
    from agents.runtime import load_policy
    from fleet.common import FLEET_CONFIG, make_env
    pol = load_policy(agent)
    env = TrajectoryRecorder(make_env(pol.kind, config or FLEET_CONFIG))
    obs, _ = env.reset(seed=seed)
    done, n = False, 0
    while not done and (max_steps is None or n < max_steps):
        obs, _, term, trunc, _ = env.step(pol.act(obs))
        done, n = term or trunc, n + 1
    return env.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", help="save a trajectory of --agent to this .pkl")
    ap.add_argument("--agent", default="ppo")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--replay", help="replay this .pkl")
    ap.add_argument("--video", help="also save the replay to .mp4 or .gif")
    a = ap.parse_args()
    if a.record:
        print("saved", record_episode(a.record, a.agent, a.config, a.seed, a.max_steps))
    if a.replay:
        replay(a.replay, a.video)
