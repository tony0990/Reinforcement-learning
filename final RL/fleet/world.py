"""A fleet of satellites, each on its own orbit around the Earth, in one shared world.

Each satellite is a full single-agent environment (fleet/common.py: Member 1 physics, Member 2
radar and Kalman tracker, Member 3 reward, Member 4/5 wrappers), so every trained policy sees
exactly the observation it was trained on. Its Hill frame is centred on its own reference orbit;
its state in that frame is only the small deviation its manoeuvres create.

Different orbits: satellite i flies a circular orbit at the configured altitude with its own
inclination and right ascension of the ascending node (RAAN), so the fleet's ground tracks and
orbit rings are all different. Two orbital planes cross along their line of nodes. When two
satellites arrive at that line together they meet head-on at 2 v sin(angle / 2), several km/s:
the most dangerous conjunction there is (Iridium 33 and Cosmos 2251 met like this in 2009).
The fleet is phased so that neighbouring satellites (0-1, 1-2, ...) really do arrive together,
which they then do twice per orbit, at both nodes. Unless one of them dodges, they collide.

Teammates are obstacles. Every tick the world predicts, from the true orbits (and each satellite's
own manoeuvres, propagated with Clohessy-Wiltshire), when and how close every pair will pass in the
next minute. A teammate that is approaching is put in the other's object list (kind "satellite",
5 m) as the standard short-term encounter model of conjunction screening: a straight line through
the predicted closest-approach point with the relative velocity there. So the radar, Kalman tracker,
burn gate, policy and collision check all see a crossing satellite exactly like any other fast
object, and the picture is refreshed every second as the orbits and manoeuvres evolve. With shared
sensing on, the fleet also broadcasts these predictions (ephemeris sharing), so a teammate is tracked
continuously instead of only when a radar pulse catches it.

Right of way: when a pair is predicted to pass closer than COORD_MISS_M within COORD_S seconds,
the fleet protocol gives them opposite roles along their orbits. The satellite with more fuel speeds
up (burns forward, along-track), the other slows down (burns backward), so one reaches the crossing
early and the other late and they never dodge into each other. Each RL agent still decides how hard
to burn; the protocol only sets the direction, and in the last COORD_LATE_S seconds a minimum burn.

An autopilot holds each satellite on its reference orbit with tiny corrective burns (charged to
its fuel) while nothing threatens it; the RL agent is in charge whenever the burn gate is open.
"""
from __future__ import annotations

import math

import numpy as np

from env.dynamics import R_EARTH, burn, cw_stm, swept_miss
from env.interfaces import Detection, Threat
from fleet.common import FLEET_CONFIG, PULSE_EVERY, SAT_ID0, make_base, wrap
from wrappers.burn_gate import risky_slots

MU = 3.986004418e14
ID_BLOCK = 10_000_000       # each satellite's generator numbers its threats from (i + 1) * ID_BLOCK
INCLINATIONS = [51.6, 97.4, 28.5, 70.0, 63.4, 86.4, 45.0, 98.7, 35.0, 80.0]   # deg, one per satellite
FIRST_MEET_S = 70.0         # the first conjunction comes this long after a reset
SEE_M = 800_000.0           # teammates farther than this are not in each other's object lists
CONJ_M = 30_000.0           # a pair closer than this is "in conjunction"; scored when it ends
LOG_M = 2_000.0             # conjunctions that came closer than this are reported
HOLD_RETURN_S = 400.0       # station-keeping: come back to the reference orbit over this long
HOLD_POS_M = 15.0           # ... once more than this far from it
HOLD_VEL = 0.02             # ... ignoring velocity errors below this (m/s)
HOLD_MAX = 0.05             # m/s per step at most, so the autopilot never stands in for a dodge
LOOK_S = 60                 # conjunction prediction horizon (s)
COORD_S = 25.0              # right-of-way protocol: active this long before a close pass
COORD_MISS_M = 50.0         # ... when the predicted pass is closer than this
COORD_LATE_S = 10.0         # ... and in the last seconds each burns at least COORD_MIN of max thrust
COORD_MIN = 0.5
COORD_FLOOR_M = 25.0        # ... but only while the predicted pass is still this close


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class SharedTracker:
    """Member 2's Kalman tracker fed with its own radar detections plus the fleet's ephemerides."""

    def __init__(self, inner, world, idx):
        self.inner, self.world, self.idx = inner, world, idx

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def update(self, detections):
        own = {d.threat_id for d in detections}
        shared = [d for d in self.world.inbox[self.idx] if d.threat_id not in own]
        self.world.inbox[self.idx] = []
        if shared:
            self.world.stats[self.idx]["shared_tracks"] += len(shared)
        return self.inner.update(list(detections) + shared)


def _set_pulse_phase(env, phase):
    """Offset the auto-pulse counter so the fleet's pulses are staggered."""
    e = env
    while e is not None:
        if "_n" in vars(e) and ("every" in vars(e) or "auto_pulse_every" in vars(e)):
            e._n = phase
        e = getattr(e, "env", None)


class FleetWorld:
    def __init__(self, kinds, config=FLEET_CONFIG, shared_sensing=True, seed=0, max_steps=None,
                 pulse_every=PULSE_EVERY, **_):
        """kinds: one "continuous" / "discrete" per satellite (the action type of its policy)."""
        self.n = len(kinds)
        self.kinds = list(kinds)
        self.pulse_every = pulse_every
        self.shared_sensing = shared_sensing
        self.inbox = [[] for _ in range(self.n)]
        self.stats = [self._blank() for _ in range(self.n)]
        self.envs, self.bases = [], []
        for i, kind in enumerate(kinds):
            base = make_base(config, conjunctions=False)
            if max_steps:
                base.cfg["max_steps"] = max_steps
            base._tracker_arg = SharedTracker(base._tracker_arg, self, i)
            base.generator._next_id = (i + 1) * ID_BLOCK
            self.bases.append(base)
            self.envs.append(wrap(base, kind, pulse_every))
        c = self.bases[0].cfg
        self.r = R_EARTH + c["altitude_km"] * 1e3
        self.n_orb = math.sqrt(MU / self.r ** 3)
        self.v = self.n_orb * self.r
        self.dt = self.bases[0].dt
        self.period = 2 * math.pi / self.n_orb
        stm = cw_stm(self.n_orb, self.dt)                 # deviation propagation, 0..LOOK_S seconds ahead
        self.stm_pows = np.empty((LOOK_S + 1, 6, 6))
        self.stm_pows[0] = np.eye(6)
        for k in range(1, LOOK_S + 1):
            self.stm_pows[k] = stm @ self.stm_pows[k - 1]
        self.enc = {}                                      # (i, j) -> predicted encounter in the next minute
        self.roles = {}                                    # satellite -> right-of-way role this tick
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.tick = 0
        self.alive = [False] * self.n
        self.events: list[dict] = []           # dodges, hits and conjunctions, for the app's log
        self.pairs = {}
        self.watch = [dict() for _ in range(self.n)]   # attackers being scored, per satellite
        self.scored = [set() for _ in range(self.n)]   # ... and those already scored
        self._next_launch = 900 * ID_BLOCK
        self._design(np.random.default_rng(seed))

    @staticmethod
    def _blank():
        return dict(hits=0, dodges=0, shared_tracks=0, lives=1, dv=0.0, conj=0, hold_dv=0.0)

    # ---------------------------------------------------------------- orbits
    def _design(self, rng):
        """Choose every satellite's plane, then phase them so that neighbours meet at their nodes."""
        n = self.n
        incs = np.array([INCLINATIONS[i % len(INCLINATIONS)] for i in range(n)]) + rng.uniform(-2, 2, n)
        self.inc = np.radians(incs)
        self.raan = np.radians((np.arange(n) * 137.5 + rng.uniform(0, 360)) % 360)   # spread round the globe
        self.P = [_rz(self.raan[i]) @ _rx(self.inc[i]) for i in range(n)]            # plane -> ECI
        self.h = np.array([P[:, 2] for P in self.P])                                  # orbit normals
        u0 = np.zeros(n)
        u0[0] = rng.uniform(0, 2 * math.pi)
        for i in range(n - 1):
            a_i, a_j = self._node(i)
            u0[i + 1] = a_j - (a_i - u0[i])        # i reaches the node exactly when i+1 does: they meet
        self.u0 = u0
        if n > 1:                                  # shift the clock so the first meeting comes soon
            self.u0 = self.u0 + self.n_orb * (min(self.meet_times()) - FIRST_MEET_S)
        self.u0 %= 2 * math.pi

    def _node(self, i):
        """Angle in plane i and in plane i+1 of their common line of nodes."""
        d = np.cross(self.h[i], self.h[i + 1])
        d /= np.linalg.norm(d)
        return (math.atan2(d @ self.P[i][:, 1], d @ self.P[i][:, 0]),
                math.atan2(d @ self.P[i + 1][:, 1], d @ self.P[i + 1][:, 0]))

    def meet_times(self):
        """First time (s from t = 0) each neighbouring pair meets; it repeats every half orbit."""
        return [((self._node(i)[0] - self.u0[i]) % math.pi) / self.n_orb for i in range(self.n - 1)]

    def next_conjunctions(self):
        """Upcoming designed meetings [(seconds from now, i, i + 1)], soonest first."""
        half, out = self.period / 2, []
        for i, m in enumerate(self.meet_times()):
            k = math.ceil((self.t - m) / half) if self.t > m else 0
            out.append((m + k * half - self.t, i, i + 1))
        return sorted(out)

    def frame(self, i, t):
        """Hill (LVLH) -> ECI rotation of satellite i's reference orbit at time t: columns radial, along, normal."""
        return self.P[i] @ _rz(self.u0[i] + self.n_orb * t)

    def orbit_path(self, i, k=160):
        """One revolution of satellite i's orbit, (k, 3) metres, ECI."""
        u = np.linspace(0, 2 * math.pi, k)
        return self.r * (np.outer(np.cos(u), self.P[i][:, 0]) + np.outer(np.sin(u), self.P[i][:, 1]))

    @property
    def t(self):
        return self.tick * self.dt

    def eci(self, i, t=None):
        """Position and velocity (ECI) of satellite i including its own manoeuvres."""
        t = self.t if t is None else t
        A = self.frame(i, t)
        s = self.bases[i].sat
        dp = A @ s[:3]
        pos = self.r * A[:, 0] + dp
        vel = self.v * A[:, 1] + A @ s[3:] + self.n_orb * np.cross(A[:, 2], dp)
        return pos, vel

    def world_pos(self, i):
        return self.eci(i)[0]

    def world_vel(self, i):
        return self.eci(i)[1]

    def is_mate(self, th):
        return th.kind == "satellite" and SAT_ID0 <= th.id < SAT_ID0 + self.n

    def _future(self, i):
        """Satellite i over the next LOOK_S seconds (1 s samples): ECI positions, velocities, Hill deviations."""
        ts = self.t + self.dt * np.arange(LOOK_S + 1)
        u = self.u0[i] + self.n_orb * ts
        c, sn = np.cos(u)[:, None], np.sin(u)[:, None]
        P = self.P[i]
        rad, alo, nor = P[:, 0] * c + P[:, 1] * sn, -P[:, 0] * sn + P[:, 1] * c, np.broadcast_to(P[:, 2], (len(ts), 3))
        dev = self.stm_pows @ self.bases[i].sat                                     # (K, 6)
        dp = rad * dev[:, :1] + alo * dev[:, 1:2] + nor * dev[:, 2:3]
        dv = rad * dev[:, 3:4] + alo * dev[:, 4:5] + nor * dev[:, 5:6]
        pos = self.r * rad + dp
        vel = self.v * alo + dv + self.n_orb * np.cross(nor, dp)
        return pos, vel, dev

    def _predict(self):
        """Closest approach of every approaching pair in the next minute, from the true orbits."""
        self.enc = {}
        live = [i for i in range(self.n) if self.alive[i]]
        if len(live) < 2:
            return
        now = {i: self.world_pos(i) for i in live}
        fut = {}
        reach = (LOOK_S + 2) * 16e3
        for a in range(len(live)):
            for b in range(a + 1, len(live)):
                i, j = live[a], live[b]
                if np.linalg.norm(now[j] - now[i]) > reach:
                    continue
                for k in (i, j):
                    if k not in fut:
                        fut[k] = self._future(k)
                d = fut[j][0] - fut[i][0]
                dist = np.linalg.norm(d, axis=1)
                k = int(np.argmin(dist))
                if k == len(dist) - 1 or (k == 0 and dist[1] > dist[0]):
                    continue                                       # beyond the horizon, or already past
                best = (dist[k], float(k), d[k])
                for k0 in (k - 1, k):                              # refine on the straight segments around k
                    if k0 < 0 or k0 + 1 >= len(d):
                        continue
                    seg = d[k0 + 1] - d[k0]
                    f = float(np.clip(-(d[k0] @ seg) / max(seg @ seg, 1e-9), 0, 1))
                    p = d[k0] + seg * f
                    if np.linalg.norm(p) < best[0]:
                        best = (float(np.linalg.norm(p)), k0 + f, p)
                miss, tca, mvec = best
                kk = min(int(round(tca)), LOOK_S)
                self.enc[(i, j)] = dict(tca=tca * self.dt, miss=float(miss), mvec=mvec,
                                        relv=fut[j][1][kk] - fut[i][1][kk], dev_i=fut[i][2][kk], dev_j=fut[j][2][kk])

    def _proxy(self, i, j):
        """Teammate j in satellite i's Hill frame as a straight-line object through the predicted encounter."""
        key, sgn = ((i, j), 1.0) if i < j else ((j, i), -1.0)
        e = self.enc.get(key)
        if e is None or e["tca"] <= 0:
            return None
        A = self.frame(i, self.t)
        m = A.T @ (sgn * e["mvec"])
        v = A.T @ (sgn * e["relv"])
        own = e["dev_i"] if sgn > 0 else e["dev_j"]           # where i itself will be at the encounter
        return Threat(SAT_ID0 + j, "satellite", own[:3] + m - v * e["tca"], v,
                      float(self.bases[j].cfg["sat_radius_m"]), 0.0, False)

    def _mates(self):
        """Refresh every satellite's teammates in its object list."""
        self._predict()
        for i, b in enumerate(self.bases):
            if not self.alive[i]:
                continue
            own = [th for th in b.threats if not self.is_mate(th)]
            mates = [self._proxy(i, j) for j in range(self.n) if j != i and self.alive[j]]
            b.threats = own + [m for m in mates if m is not None]

    def _share_ephemerides(self):
        """Cooperative satellites tell each other where they will be after this step."""
        if not self.shared_sensing:
            return
        for i, b in enumerate(self.bases):
            if self.alive[i]:
                self.inbox[i] = [Detection(th.id, th.pos + th.vel * self.dt, th.vel.copy())
                                 for th in b.threats if self.is_mate(th)]

    # ---------------------------------------------------------------- right of way
    def _coordinate(self, actions):
        """Opposite along-track roles for every pair heading for a close pass (see the module docstring)."""
        self.roles = {}
        for (i, j), e in sorted(self.enc.items(), key=lambda kv: kv[1]["tca"]):
            if not (0 < e["tca"] <= COORD_S and e["miss"] < COORD_MISS_M):
                continue
            if actions[i] is None or actions[j] is None or i in self.roles or j in self.roles:
                continue
            fast, slow = (i, j) if self.bases[i].fuel >= self.bases[j].fuel else (j, i)
            self.roles[fast] = dict(role="speed up", other=slow, tca=e["tca"], miss=e["miss"])
            self.roles[slow] = dict(role="slow down", other=fast, tca=e["tca"], miss=e["miss"])
        acts = list(actions)
        for k, r in self.roles.items():
            acts[k] = self._along(k, acts[k], 1.0 if r["role"] == "speed up" else -1.0, r["tca"])
            r["frac"] = self._frac
        return acts

    def _along(self, k, a, sign, tca):
        """The agent's own burn strength, turned forward (+1) or backward (-1) along the orbit."""
        r = self.roles[k]
        floor = COORD_MIN if tca <= COORD_LATE_S and r["miss"] < COORD_FLOOR_M else 0.0
        if self.kinds[k] == "discrete":
            from wrappers.discrete_actions import STRENGTHS
            table = self.envs[k].table
            ai = int(a)
            m = float(np.linalg.norm(table[ai][:3])) if 0 < ai < len(table) - 1 else 0.0
            m = max(m, floor)
            self._frac = m
            if m <= 0:
                return a
            s_idx = int(np.argmin([abs(m - x) for x in STRENGTHS]))
            return 1 + 6 * s_idx + (2 if sign > 0 else 3)        # table order: +x -x +y -y +z -z per strength
        a = np.asarray(a, np.float32)
        m = max(min(float(np.linalg.norm(a[:3])), 1.0), floor)
        self._frac = m
        out = a.copy()
        out[:3] = 0
        out[1] = sign * m
        return out

    # ---------------------------------------------------------------- lifecycle
    def reset(self, seed=None):
        seed = self.seed if seed is None else seed
        self.tick = 0
        self._design(np.random.default_rng(seed))
        self.inbox = [[] for _ in range(self.n)]
        self.alive = [False] * self.n
        self.pairs = {}
        self.watch = [dict() for _ in range(self.n)]
        self.scored = [set() for _ in range(self.n)]
        return [self.reset_sat(i, seed + 7919 * i) for i in range(self.n)]

    def reset_sat(self, i, seed=None):
        obs, _ = self.envs[i].reset(seed=seed)
        _set_pulse_phase(self.envs[i], (i + self.tick) % self.pulse_every)
        self.alive[i] = True
        self.watch[i] = {}
        self.scored[i] = set()
        self._mates()
        return obs

    def step(self, actions):
        """actions: one per satellite, None for a satellite that is out (destroyed, waiting to respawn).
        Returns one (obs, reward, terminated, truncated, info) per satellite, None where it did not step."""
        prev = np.array([self.world_pos(i) for i in range(self.n)])
        self._share_ephemerides()
        actions = self._coordinate(actions)
        out = [None if a is None else env.step(a) for env, a in zip(self.envs, actions)]
        self.tick += 1
        for i in range(self.n):
            if out[i] is not None and out[i][2]:
                self.alive[i] = False
        pos = np.array([self.world_pos(i) for i in range(self.n)])
        self._score_passes(out)
        self._score_conjunctions(prev, pos, out)
        self._hold_slots()
        self._mates()
        for i in range(self.n):
            if out[i] is None:
                continue
            info = out[i][4]
            st = self.stats[i]
            st["dv"] += float(info.get("dv", 0.0))
            if info.get("collision"):
                st["hits"] += 1
        return out

    # ---------------------------------------------------------------- scoring
    def _score_passes(self, out):
        """An object aimed at a satellite that went past without hitting it counts as a dodge."""
        for i, b in enumerate(self.bases):
            w = self.watch[i]
            if out[i] is None:
                w.clear()
                continue
            done = self.scored[i]
            for th in b.threats:
                if th.attack and th.kind != "satellite" and th.id not in w and th.id not in done:
                    w[th.id] = th
            for tid, th in list(w.items()):
                rel = th.pos - b.sat[:3]
                prev = getattr(th, "prev_rel", None)
                if prev is not None:
                    th.miss = min(getattr(th, "miss", np.inf), swept_miss(prev, rel))
                th.prev_rel = rel
                hit = bool(out[i][2]) and getattr(th, "miss", np.inf) < b.cfg["sat_radius_m"] + th.radius + 1
                if hit or (prev is not None and rel @ (th.vel - b.sat[3:]) > 0):
                    del w[tid]
                    done.add(tid)
                    if not hit:
                        self.stats[i]["dodges"] += 1
                    self.events.append(dict(tick=self.tick, sat=i, id=th.id, kind=th.kind, hit=hit,
                                            miss=float(getattr(th, "miss", np.inf)),
                                            speed=float(np.linalg.norm(th.vel)) / 1e3,
                                            launched=bool(getattr(th, "launched", False))))

    def _score_conjunctions(self, prev, pos, out):
        """Satellite pairs passing each other. A collision destroys both."""
        for i in range(self.n):
            for j in range(i + 1, self.n):
                key = (i, j)
                live = (self.alive[i] or out[i] is not None) and (self.alive[j] or out[j] is not None)
                d = float(np.linalg.norm(pos[j] - pos[i]))
                st = self.pairs.get(key)
                if st is None:
                    if not (d < CONJ_M and self.alive[i] and self.alive[j]):
                        continue
                    st = self.pairs[key] = dict(miss=d)
                if d > CONJ_M or not live:
                    self.pairs.pop(key)
                    continue
                if st.get("done"):
                    continue
                st["miss"] = min(st["miss"], swept_miss(prev[j] - prev[i], pos[j] - pos[i]))
                hard = self.bases[i].cfg["sat_radius_m"] + self.bases[j].cfg["sat_radius_m"]
                relv = self.world_vel(j) - self.world_vel(i)
                speed = float(np.linalg.norm(relv)) / 1e3
                if st["miss"] < hard:
                    for k in (i, j):
                        if out[k] is not None and not out[k][2]:
                            o, r, _, tr, info = out[k]
                            out[k] = (o, r - 100.0, True, tr, dict(info, collision=True))
                        self.alive[k] = False
                    st["done"] = True
                    self.events.append(dict(tick=self.tick, sat=i, other=j, kind="conjunction", hit=True,
                                            miss=st["miss"], speed=speed))
                elif (pos[j] - pos[i]) @ relv > 0:                       # moving apart: the pass is over
                    st["done"] = True
                    if st["miss"] < LOG_M:
                        for k in (i, j):
                            self.stats[k]["conj"] += 1
                        self.events.append(dict(tick=self.tick, sat=i, other=j, kind="conjunction", hit=False,
                                                miss=st["miss"], speed=speed))

    def _hold_slots(self):
        """Autopilot station-keeping while nothing threatens: drift back to the reference orbit over
        HOLD_RETURN_S seconds (velocity target -r / T, deadbanded), at most HOLD_MAX m/s per step."""
        for i, b in enumerate(self.bases):
            if not self.alive[i] or b.fuel <= 0 or i in self.roles:
                continue
            r, v = b.sat[:3], b.sat[3:]
            if np.linalg.norm(r) < HOLD_POS_M and np.linalg.norm(v) < HOLD_VEL:
                continue
            obs = b._obs()
            if risky_slots(obs[:7 + 7 * b.cfg["threat_slots"]], b.cfg["sensor_range_m"]).any():
                continue
            target = -r / HOLD_RETURN_S if np.linalg.norm(r) > HOLD_POS_M else np.zeros(3)
            dv = target - v
            mag = float(np.linalg.norm(dv))
            if mag < HOLD_VEL:
                continue
            if mag > HOLD_MAX:
                dv *= HOLD_MAX / mag
                mag = HOLD_MAX
            got, b.fuel = burn(mag, b.cfg["dry_mass_kg"], b.fuel, b.cfg["isp_s"])
            b.sat[3:] += dv / mag * got
            self.stats[i]["hold_dv"] += got

    # ---------------------------------------------------------------- user interaction
    def launch(self, target, kind="meteoroid", speed_kms=None, direction=None, miss_m=None, warning_s=None):
        """Fire an object straight at satellite `target` (it arrives in warning_s seconds)."""
        base = self.bases[target]
        tc = base.cfg["threats"]
        warn = warning_s or tc["warning_time_s"]
        if speed_kms is None:
            lo, hi = tc["meteoroid_speed_kms"] if kind == "meteoroid" else tc["debris_speed_kms"]
            speed_kms = lo + (hi - lo) * self.rng.beta(2, 5)
        u = self.rng.normal(size=3) if direction is None else np.asarray(direction, float)
        u = u / np.linalg.norm(u)
        perp = np.cross(u, self.rng.normal(size=3))
        perp /= np.linalg.norm(perp)
        miss = self.rng.uniform(0, tc["attack_miss_m"]) if miss_m is None else miss_m
        sat = base.sat
        aim = sat[:3] + sat[3:] * warn
        lo, hi = tc.get("meteoroid_radius_m", (0.05, 0.5)) if kind == "meteoroid" else (0.05, 0.5)
        self._next_launch += 1
        th = Threat(self._next_launch, kind, aim + u * speed_kms * 1e3 * warn + perp * miss,
                    -u * speed_kms * 1e3, float(self.rng.uniform(lo, hi)), base.t, True)
        th.owner, th.launched = target, True
        base.threats.append(th)
        return th

    def barrage(self, count=8, target=None):
        """A meteor storm: `count` objects, spread over the fleet (or all at one satellite)."""
        out = []
        alive = [i for i in range(self.n) if self.alive[i]] or list(range(self.n))
        for k in range(count):
            tgt = target if target is not None else int(self.rng.choice(alive))
            out.append(self.launch(tgt, warning_s=self.bases[tgt].cfg["threats"]["warning_time_s"] + k * 0.7))
        return out
