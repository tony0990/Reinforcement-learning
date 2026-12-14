"""Particles for thruster exhaust, explosions, smoke and sparks, drawn as cached glow sprites."""
import numpy as np
import pygame

PLUME, FIRE, SMOKE, SPARK, GLOW = range(5)
RAMPS = {
    PLUME: ([0, 0.2, 0.55, 1], [(215, 232, 255), (255, 210, 150), (240, 125, 55), (20, 6, 2)]),
    FIRE: ([0, 0.1, 0.3, 0.6, 1], [(255, 255, 240), (255, 228, 135), (255, 145, 45), (170, 50, 18), (18, 5, 2)]),
    SMOKE: ([0, 1], [(92, 90, 96), (58, 58, 64)]),
    SPARK: ([0, 1], [(255, 244, 200), (255, 140, 50)]),
    GLOW: ([0, 1], [(255, 252, 235), (255, 252, 235)]),
}
STEPS = 16
SIZES = np.array([3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 86, 115, 150, 200, 260, 340, 440, 600])


def ramp(kind, t):
    xs, cols = RAMPS[kind]
    cols = np.array(cols, float)
    return np.array([np.interp(t, xs, cols[:, c]) for c in range(3)])


_cache = {}


def sprite(kind, t_step, size_idx, tint=None):
    """Radial glow sprite. Additive kinds are RGB on black; smoke is alpha-blended."""
    key = (kind, t_step, size_idx, tint)
    s = _cache.get(key)
    if s is not None:
        return s
    size = int(SIZES[size_idx])
    t = t_step / (STEPS - 1)
    r = size / 2
    y, x = np.mgrid[0:size, 0:size] + 0.5
    g = np.clip(1 - np.hypot(x - r, y - r) / r, 0, 1) ** 2
    rgb = np.array(tint, float) if tint is not None else ramp(kind, t)
    if kind == SMOKE:
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        s.fill((*rgb.astype(int), 0))
        a = pygame.surfarray.pixels_alpha(s)
        a[:] = (g.T * 150 * (1 - t) * min(1.0, t * 6 + 0.05)).astype(np.uint8)
        del a
    else:
        fade = (1 - t) ** 0.6 if kind in (PLUME, FIRE) else 1.0
        img = (g[..., None] * rgb * fade).clip(0, 255).astype(np.uint8)
        s = pygame.surfarray.make_surface(img.transpose(1, 0, 2))
    _cache[key] = s
    return s


def glow(add, pos, diameter, rgb):
    """One additive glow blob, e.g. a meteoroid head or the explosion flash."""
    i = int(np.clip(np.searchsorted(SIZES, diameter), 0, len(SIZES) - 1))
    tint = tuple(int(c) // 8 * 8 for c in rgb)   # quantised so the sprite cache stays small
    spr = sprite(GLOW, 0, i, tint)
    d = SIZES[i]
    add.blit(spr, (pos[0] - d / 2, pos[1] - d / 2), special_flags=pygame.BLEND_ADD)


class Particles:
    def __init__(self, cap=5000):
        self.cap, self.n = cap, 0
        self.pos = np.zeros((cap, 3))
        self.vel = np.zeros((cap, 3))
        self.age = np.zeros(cap)
        self.life = np.ones(cap)
        self.s0 = np.zeros(cap)
        self.s1 = np.zeros(cap)
        self.drag = np.zeros(cap)
        self.kind = np.zeros(cap, np.int8)

    def clear(self):
        self.n = 0

    def emit(self, pos, vel, life, s0, s1, kind, drag=0.0):
        k = min(len(vel), self.cap - self.n)
        if k <= 0:
            return
        sl = slice(self.n, self.n + k)
        self.pos[sl] = np.broadcast_to(pos, (len(vel), 3))[:k]
        self.vel[sl] = vel[:k]
        self.age[sl] = 0
        self.life[sl] = np.broadcast_to(life, (len(vel),))[:k]
        self.s0[sl], self.s1[sl], self.drag[sl], self.kind[sl] = s0, s1, drag, kind
        self.n += k

    def update(self, dt):
        n = self.n
        if not n:
            return
        self.age[:n] += dt
        self.vel[:n] *= np.exp(-self.drag[:n] * dt)[:, None]
        self.pos[:n] += self.vel[:n] * dt
        keep = np.flatnonzero(self.age[:n] < self.life[:n])
        m = len(keep)
        for a in (self.pos, self.vel, self.age, self.life, self.s0, self.s1, self.drag, self.kind):
            a[:m] = a[keep]
        self.n = m

    def draw(self, cam, add, surf):
        n = self.n
        if not n:
            return
        pc = cam.to_cam(self.pos[:n])
        idx = np.flatnonzero(pc[:, 2] > 0.3)
        if not len(idx):
            return
        sp = cam.project(pc[idx])
        t = np.clip(self.age[idx] / self.life[idx], 0, 1)
        dpx = cam.f * (self.s0[idx] + (self.s1[idx] - self.s0[idx]) * t) / pc[idx, 2] * 2
        si = np.clip(np.searchsorted(SIZES, dpx), 0, len(SIZES) - 1)
        ts = (t * (STEPS - 1)).astype(int)
        kinds = self.kind[idx]
        tails = cam.project(cam.to_cam(self.pos[idx] - self.vel[idx] * 0.035))
        on = (sp[:, 0] > -300) & (sp[:, 0] < 1580) & (sp[:, 1] > -300) & (sp[:, 1] < 1020)
        smoke, glow = [], []                        # batched: one blits() call is far cheaper than many blit()s
        half = SIZES[si] / 2
        for j in np.flatnonzero(on):
            k = kinds[j]
            if k == SPARK:
                c = ramp(SPARK, t[j]) * (1 - t[j])
                pygame.draw.line(add, c, sp[j], tails[j], 2)
                continue
            dest = (sp[j, 0] - half[j], sp[j, 1] - half[j])
            if k == SMOKE:
                smoke.append((sprite(SMOKE, ts[j], si[j]), dest))
            else:
                glow.append((sprite(k, ts[j], si[j]), dest, None, pygame.BLEND_ADD))
        if smoke:
            surf.blits(smoke, doreturn=False)
        if glow:
            add.blits(glow, doreturn=False)
