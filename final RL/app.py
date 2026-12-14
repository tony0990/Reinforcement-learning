"""ORBIT-RL fleet app: every trained RL technique flies its own satellite in one shared threat field,
and a panel on the left explains each decision.

    python app.py                                   all trained agents
    python app.py --agents ppo,sac,marl             a chosen few
    python app.py --no-shared                       satellites do not share radar tracks
    python app.py --record fleet.mp4 --seconds 60   record a video and quit

Keys
    M or click in space   throw a meteoroid at the followed satellite (a click picks the direction)
    B                     meteor storm across the whole fleet
    Tab, Left / Right, 1-8, the < > buttons, the numbered chips or a row in the panel: follow another satellite
    O                     open / close the orbit map                F  auto-follow the satellite about to be hit
    S                     shared sensing on / off           [ ]  sensing wave every fewer / more seconds
    N  day / night        C  camera view        P  pause        V  start / stop recording        R  restart
    Esc  quit
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# tiny matrix products (one policy step) run fastest on one thread; a thread pool per call only adds overhead
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

if getattr(sys, "frozen", False):                       # running from the .exe: data sits next to the code
    os.chdir(getattr(sys, "_MEIPASS", Path(sys.executable).parent))

import numpy as np
import pygame

from agents.runtime import POLICY_DIR, available, load_policy
from fleet.common import FLEET_CONFIG
from fleet.world import FleetWorld
from render.fleet_view import AMBER, DIM, GOOD, ROSE, FleetRenderer
from render.renderer import events, impact_unavoidable
from xai.explain import explain

RESPAWN_S = 5


class FleetApp:
    def __init__(self, algos, config=FLEET_CONFIG, shared=True, seed=None):
        self.algos = algos
        self.policies = [load_policy(a) for a in algos]
        self.rules = []
        for a in algos:
            path = POLICY_DIR / f"{a}_rules.json"
            if path.exists():
                from xai.surrogate import Rules
                self.rules.append(Rules.load(path))
            else:
                self.rules.append(None)
        self.seed = int(time.time()) % 100_000 if seed is None else seed
        self.world = FleetWorld([p.kind for p in self.policies], config, shared_sensing=shared,
                                seed=self.seed, max_steps=10 ** 9)
        self.focus = algos.index("marl") if "marl" in algos else 0
        self.paused, self.auto_follow = False, False      # F: cut to whichever satellite is about to be hit
        self.log = deque(maxlen=80)
        # explanations (SHAP, what-ifs, rules) are worked out on a side thread so a tick never stalls
        # the animation; they land in the panel a frame or two after the decision
        self._xai = ThreadPoolExecutor(1)
        self._xai_jobs = deque()
        self.renderer = None
        self.restart()
        self.renderer = FleetRenderer(self)

    # ---------------------------------------------------------------- lifecycle
    def restart(self):
        self.obs = self.world.reset(self.seed)
        for p in self.policies:
            p.reset()
        self.dead = [0] * self.world.n
        self.cards = [None] * self.world.n
        self.burning = [False] * self.world.n
        self._xai_jobs = deque()
        self.world.events.clear()
        self.note(f"Fleet of {self.world.n} satellites, each in its own orbital plane. Their orbits cross, so "
                  f"every pair meets twice per orbit and must dodge the other. "
                  f"Shared sensing {'on' if self.world.shared_sensing else 'off'}.", DIM)
        self.note("Click anywhere in space to throw a meteoroid from that direction, or press M. "
                  "B: meteor storm. The < > buttons, Left / Right or Tab: switch satellite. O: orbit map. P pause, V record.", DIM)
        if self.renderer:
            self.renderer.prev_world = None
            for path in self.renderer.paths:
                path.clear()
            self.renderer.set_focus(self.focus)

    def note(self, text, color=DIM, ink=None):
        self.log.append(dict(text=text, color=color, **({"ink": ink} if ink else {})))

    def set_focus(self, k):
        if k is not None and 0 <= k < self.world.n and k != self.focus:
            self.focus = k
            self.renderer.set_focus(k)

    # ---------------------------------------------------------------- one tick
    def step(self):
        w = self.world
        self.collect_explanations(wait=len(self._xai_jobs) > 4 * w.n)     # never fall far behind
        acts, decided = [], []
        for i, pol in enumerate(self.policies):
            if self.dead[i]:
                acts.append(None)
                decided.append(None)
                continue
            o = self.obs[i]
            a = pol.act(o)
            acts.append(a)
            decided.append((o, pol.dv_batch(o[None])[0], w.bases[i].fuel, w.bases[i].t))
        res = w.step(acts)
        for i, pol in enumerate(self.policies):
            if res[i] is None:
                self.dead[i] -= 1
                if self.dead[i] <= 0:
                    self.dead[i] = 0
                    self.obs[i] = w.reset_sat(i)
                    pol.reset()
                    w.stats[i]["lives"] += 1
                    self.note(f"{pol.name} is back on station with a full tank.", pol.color)
                    if i == self.focus:
                        self.renderer.set_focus(i)
                continue
            o, r, term, trunc, info = res[i]
            o0, _, fuel0, t0 = decided[i]
            # explain the burn that really happened (after the burn gate, the fuel left and right of way)
            self._explain(i, o0, w.bases[i].last_dv.copy(), fuel0, t0, w.roles.get(i))
            self.obs[i] = o
            if term:
                self.dead[i] = RESPAWN_S
                self.note(f"{pol.name} was hit and destroyed. It respawns in {RESPAWN_S} s.", ROSE, ROSE)
                if i != self.focus:
                    self.renderer.booms.add(i)
            elif trunc:
                self.obs[i] = w.reset_sat(i)
                pol.reset()
        for ev in w.events:
            pol = self.policies[ev["sat"]]
            if ev.get("kind") == "conjunction":
                other = self.policies[ev["other"]]
                if ev["hit"]:
                    self.note(f"{pol.name} and {other.name} collided where their orbits cross "
                              f"({ev['speed']:.1f} km/s): both destroyed.", ROSE, ROSE)
                    for k in (ev["sat"], ev["other"]):
                        if k != self.focus:
                            self.renderer.booms.add(k)
                else:
                    self.note(f"{pol.name} and {other.name} met where their orbits cross and passed "
                              f"{ev['miss']:.0f} m apart at {ev['speed']:.1f} km/s.", other.color, GOOD)
                continue
            what = ("Your meteoroid" if ev["launched"] else f"A {ev['speed']:.0f} km/s {ev['kind']}")
            if not ev["hit"] and math.isfinite(ev["miss"]):
                self.note(f"{pol.name} dodged: {what.lower() if not ev['launched'] else what} passed {ev['miss']:.0f} m away.",
                          pol.color, GOOD if ev["launched"] else None)
        w.events.clear()
        if self.auto_follow:
            self._follow_danger()

    def _explain(self, i, obs, dv, fuel, t, role=None):
        pol, base = self.policies[i], self.world.bases[i]
        burn = float(np.linalg.norm(dv)) > 1e-6
        focus = i == self.focus
        job = None
        if burn or focus:
            # shallow copy: keeps the LSTM state this decision used (act() replaces, never mutates, it)
            job = self._xai.submit(explain, copy.copy(pol), np.array(obs), np.array(dv), base.cfg, fuel,
                                   self.rules[i], with_shap=focus)
        self._xai_jobs.append((i, job, burn, t, dict(role) if role else None))

    def collect_explanations(self, wait=False):
        """Apply finished explanations, oldest first, so log lines keep their order."""
        while self._xai_jobs:
            i, job, burn, t, role = self._xai_jobs[0]
            if job is not None and not (wait or job.done()):
                return
            self._xai_jobs.popleft()
            if job is None:
                self.burning[i] = False
                continue
            self._use_explanation(i, job.result(), burn, t, role)

    def _use_explanation(self, i, e, burn, t, role=None):
        pol = self.policies[i]
        if role:
            other = self.policies[role["other"]].name
            why = ("it has more fuel left" if role["role"] == "speed up" else f"{other} has more fuel left")
            lead = (f"Right of way: {pol.name} and {other} reach the crossing of their orbits in {role['tca']:.0f} s "
                    f"(predicted pass {role['miss']:.0f} m). {pol.name} {'speeds up' if role['role'] == 'speed up' else 'slows down'} along its orbit because "
                    f"{why}, so the two never dodge into each other. ")
            e = dict(e, text=lead + e["text"], role=role)
        danger = e["rows"][0]["miss"] < 50
        if burn or danger or self.cards[i] is None and e["n_tracked"]:
            self.cards[i] = (e, t)
        if burn and not self.burning[i]:                           # first burn of a manoeuvre: log the reason
            self.note(e["text"], pol.color)
        self.burning[i] = burn

    def _follow_danger(self):
        """Cut to a satellite that can no longer escape, so its last seconds play in slow motion."""
        w = self.world
        for i, base in enumerate(w.bases):
            if self.dead[i] or i == self.focus:
                continue
            for th in base.threats:
                if impact_unavoidable(th.pos - base.sat[:3], th.vel - base.sat[3:],
                                      base.cfg["sat_radius_m"] + th.radius, base.cfg["max_dv_per_step"], base.dt):
                    self.set_focus(i)
                    self.note(f"Impact on {self.policies[i].name} is now unavoidable: following it.", ROSE)
                    return

    # ---------------------------------------------------------------- commands
    def command(self, what, arg=None):
        w = self.world
        if what == "launch" or what == "launch_from":
            if self.dead[self.focus]:
                return
            th = w.launch(self.focus, direction=arg)
            self.note(f"You threw a {np.linalg.norm(th.vel) / 1e3:.0f} km/s meteoroid at {self.policies[self.focus].name}. "
                      f"Impact in {w.bases[self.focus].cfg['threats']['warning_time_s']} s.", AMBER, AMBER)
        elif what == "storm":
            w.barrage(2 * w.n)
            self.note(f"Meteor storm: {2 * w.n} meteoroids are coming at the fleet.", AMBER, AMBER)
        elif what == "share":
            w.shared_sensing = not w.shared_sensing
            self.note(f"Shared sensing {'on: every radar contact is broadcast to the fleet' if w.shared_sensing else 'off: each satellite only sees its own radar'}.", DIM)
        elif what == "pulse":
            self.set_pulse(w.pulse_every % 6 + 1)

    def set_pulse(self, every):
        w = self.world
        w.pulse_every = int(np.clip(every, 1, 6))
        for env in w.envs:
            e = env
            while e is not None:
                if "every" in vars(e):
                    e.every = w.pulse_every
                if "auto_pulse_every" in vars(e):
                    e.auto_pulse_every = w.pulse_every
                e = getattr(e, "env", None)
        self.note(f"Sensing wave every {w.pulse_every} s (the agents were trained with 3 s).", DIM)

    # ---------------------------------------------------------------- main loop
    def handle(self, e):
        r = self.renderer
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
            return False
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < r.panel.get_width():
            self.set_focus(r.panel_click(e.pos))
            return True
        if r.handle_event(e):
            return True
        if e.type == pygame.KEYDOWN:
            k = e.key
            if k == pygame.K_m:
                self.command("launch")
            elif k == pygame.K_b:
                self.command("storm")
            elif k == pygame.K_s:
                self.command("share")
            elif k == pygame.K_LEFTBRACKET:
                self.set_pulse(self.world.pulse_every - 1)
            elif k == pygame.K_RIGHTBRACKET:
                self.set_pulse(self.world.pulse_every + 1)
            elif k == pygame.K_TAB:
                self.set_focus((self.focus + 1) % self.world.n)
            elif k in (pygame.K_LEFT, pygame.K_RIGHT):
                self.set_focus((self.focus + (1 if k == pygame.K_RIGHT else -1)) % self.world.n)
            elif k == pygame.K_o:
                self.renderer.show_map = not self.renderer.show_map
            elif pygame.K_1 <= k <= pygame.K_9:
                self.set_focus(k - pygame.K_1)
            elif k == pygame.K_p:
                self.paused = not self.paused
            elif k == pygame.K_f:
                self.auto_follow = not self.auto_follow
                self.note(f"Auto-follow of unavoidable impacts {'on' if self.auto_follow else 'off'}.", DIM)
            elif k == pygame.K_r:
                self.seed += 1
                self.restart()
            elif k == pygame.K_v:
                self.toggle_recording()
        return True

    def toggle_recording(self, path=None):
        from render.recorder import VideoRecorder
        r = self.renderer
        if r.recorder is None:
            path = path or f"recordings/fleet_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            r.recorder = VideoRecorder(path)
            self.note(f"Recording to {path}. Press V to stop.", AMBER)
        else:
            out = r.recorder.close()
            r.recorder = None
            self.note(f"Saved {out}.", GOOD)

    def run(self, seconds=None, record=None):
        if record:
            self.toggle_recording(record)
        t0 = time.time()
        running = True
        while running:
            for e in events():
                running = self.handle(e) and running
            if not running:
                break
            if not self.paused:
                self.step()
            self.renderer.tick()
            if seconds and time.time() - t0 > seconds:
                break
        if self.renderer.recorder is not None:
            self.toggle_recording()
        pygame.quit()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", default=None, help="comma list from: " + ", ".join(available()))
    ap.add_argument("--config", default=FLEET_CONFIG)
    ap.add_argument("--no-shared", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--record", default=None, help="save the run to this .mp4 or .gif")
    ap.add_argument("--seconds", type=float, default=None, help="quit after this many seconds")
    a = ap.parse_args()
    algos = a.agents.split(",") if a.agents else available()
    if not algos:
        sys.exit(f"No trained policies in {POLICY_DIR}. Run: python -m agents.export")
    FleetApp(algos, a.config, not a.no_shared, a.seed).run(a.seconds, a.record)


if __name__ == "__main__":
    main()
