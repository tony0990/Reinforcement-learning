"""Polygon satellite model: gold-foil bus, sun-tracking solar wings, high-gain dish, thrusters.

Body frame = Hill frame (x radial/zenith, y along-track, z cross-track), metres. The satellite
holds a nadir-pointing attitude, so its dish faces Earth and the wings turn about z to face the Sun.
"""
import math

import numpy as np
import pygame

FOIL = np.array([214, 162, 62.0])
SILVER = np.array([196, 200, 210.0])
WHITE = np.array([228, 230, 234.0])
CELL = np.array([28, 46, 110.0])
FRAME = np.array([140, 144, 156.0])
BACK = np.array([176, 176, 182.0])
METAL = np.array([122, 124, 132.0])
DARK = np.array([46, 46, 52.0])
LENS = np.array([16, 18, 26.0])
SPEC = {"foil": (9, 0.5), "panel": (40, 0.9), "white": (14, 0.25), "metal": (24, 0.45), "dark": (8, 0.1)}
EARTHSHINE = np.array([0.5, 0.65, 1.0]) * 0.32

# thruster on each face: (axis, sign) -> (nozzle base, outward direction). Firing pushes the
# satellite the opposite way, so a +dv along an axis fires the nozzle on the minus face.
THRUSTERS = {
    (0, 1): ((0.9, 0.35, -0.35), (1, 0, 0)), (0, -1): ((-0.9, 0.42, 0.42), (-1, 0, 0)),
    (1, 1): ((0.3, 0.7, 0.0), (0, 1, 0)), (1, -1): ((0.3, -0.7, 0.0), (0, -1, 0)),
    (2, 1): ((0.5, 0.0, 0.7), (0, 0, 1)), (2, -1): ((0.5, 0.0, -0.7), (0, 0, -1)),
}
NOZZLE_LEN = 0.22


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _orient(verts, outward):
    n = np.cross(verts[1] - verts[0], verts[2] - verts[0])
    return verts if n @ np.asarray(outward, float) >= 0 else verts[::-1].copy()


def _quad(c, u, v):
    return np.array([c - u - v, c + u - v, c + u + v, c - u + v])


def _perp(axis):
    p = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    p = _unit(p)
    return p, np.cross(axis, p)


def _box(c, h, style, rng, crinkle=1):
    """Box with outward faces; crinkle > 1 splits faces into jittered tiles (crumpled foil)."""
    c, E, faces = np.asarray(c, float), np.eye(3), []
    for k in range(3):
        a, b = [j for j in range(3) if j != k]
        for s in (1, -1):
            col, mat = style(k, s)
            fc, u, v = c + s * h[k] * E[k], E[a] * h[a], E[b] * h[b]
            if np.cross(u, v) @ (s * E[k]) < 0:
                u, v = v, u
            n = crinkle
            for i in range(n):
                for j in range(n):
                    sc = fc + u * ((2 * i + 1) / n - 1) + v * ((2 * j + 1) / n - 1)
                    jit = 1 + rng.uniform(-0.16, 0.16) if n > 1 else 1.0
                    faces.append((_quad(sc, u / n, v / n), col * jit, mat, None))
    return faces


def _nozzle(base, axis, r0=0.07, r1=0.13, segs=8):
    base, axis = np.asarray(base, float), _unit(axis)
    p, q = _perp(axis)
    ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    radial = [math.cos(a) * p + math.sin(a) * q for a in ang]
    ring0 = [base + r0 * r for r in radial]
    ring1 = [base + axis * NOZZLE_LEN + r1 * r for r in radial]
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        quad = np.array([ring0[i], ring0[j], ring1[j], ring1[i]])
        faces.append((_orient(quad, radial[i] + radial[j]), METAL, "metal", None))
    faces.append((_orient(np.array(ring1), axis), LENS, "dark", None))
    return faces


def _dish(vertex, axis, R=0.62, depth=0.3, segs=18):
    vertex, axis = np.asarray(vertex, float), _unit(axis)
    p, q = _perp(axis)
    rim = [vertex + axis * depth + R * (math.cos(a) * p + math.sin(a) * q)
           for a in np.linspace(0, 2 * math.pi, segs, endpoint=False)]
    return [(np.array([vertex, rim[i], rim[(i + 1) % segs]]), WHITE, "white", WHITE * 0.8) for i in range(segs)]


KMAX = 8   # faces are padded to 8 vertices so the whole mesh is one array


class MeshData:
    def __init__(self, faces, part_ids, sort_parts, wing_parts):
        F = len(faces)
        self.K = np.array([len(f[0]) for f in faces])
        self.V = np.zeros((F, KMAX, 3))
        for i, (v, *_) in enumerate(faces):
            self.V[i, :len(v)] = v
            self.V[i, len(v):] = v[-1]
        self.w = (np.arange(KMAX)[None] < self.K[:, None]) / self.K[:, None]
        self.col = np.array([f[1] for f in faces], float)
        self.has_back = np.array([f[3] is not None for f in faces])
        self.back = np.array([f[1] if f[3] is None else f[3] for f in faces], float)
        self.spec_p = np.array([SPEC[f[2]][0] for f in faces], float)
        self.spec_k = np.array([SPEC[f[2]][1] for f in faces], float)
        self.part = np.array(part_ids)
        self.sort_inner = np.array(sort_parts)[self.part]
        self.wing = np.array(wing_parts)[self.part]


class SatelliteModel:
    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        faces, part_ids, sort_parts, wing_parts = [], [], [], []

        def add(fs, sort=False, wing=False):
            part_ids.extend([len(sort_parts)] * len(fs))
            faces.extend(fs)
            sort_parts.append(sort)
            wing_parts.append(wing)

        solid = lambda col, mat: (lambda k, s: (col, mat))
        add(_box((0, 0, 0), (0.9, 0.7, 0.7),
                 lambda k, s: (SILVER, "metal") if (k == 0 and s > 0) else (FOIL, "foil"), rng, crinkle=4))
        add(_box((0.98, -0.38, 0.3), (0.08, 0.07, 0.07), solid(DARK, "dark"), rng))      # star trackers
        add(_box((0.98, -0.38, -0.3), (0.08, 0.07, 0.07), solid(DARK, "dark"), rng))
        add(_box((1.25, 0.45, -0.45), (0.35, 0.016, 0.016), solid(WHITE, "white"), rng))  # omni antenna
        add(_box((-1.0, 0, 0), (0.1, 0.07, 0.07), solid(METAL, "metal"), rng))           # dish mount
        add(_dish((-1.1, 0, 0), (-1, 0, 0)), sort=True)
        add(_box((-1.36, 0, 0), (0.05, 0.045, 0.045), solid(DARK, "dark"), rng))         # feed horn
        for base, axis in THRUSTERS.values():
            add(_nozzle(base, axis), sort=True)
        for s in (1, -1):
            add(_box((0, 0, s * 1.1), (0.035, 0.035, 0.4), solid(METAL, "metal"), rng), wing=True)
            for zc in (2.65, 4.95):
                c, u, v = np.array([0, 0, s * zc]), np.array([0, 0.85, 0]), np.array([0, 0, 1.12])
                fs = [(_orient(_quad(c, u, v), (1, 0, 0)), FRAME, "metal", BACK)]
                for i in range(4):
                    for j in range(6):
                        cc = c + np.array([0.012, 0, 0]) + u * ((2 * i + 1) / 4 - 1) + v * ((2 * j + 1) / 6 - 1)
                        fs.append((_orient(_quad(cc, u / 4 * 0.9, v / 6 * 0.92), (1, 0, 0)),
                                   CELL * (1 + rng.uniform(-0.08, 0.08)), "panel", None))
                add(fs, wing=True)
        self.mesh = MeshData(faces, part_ids, sort_parts, wing_parts)

    @staticmethod
    def nozzle_exit(key):
        base, axis = THRUSTERS[key]
        return np.asarray(base, float) + np.asarray(axis, float) * NOZZLE_LEN, np.asarray(axis, float)

    def world(self, pos, wing_angle):
        c, s = math.cos(wing_angle), math.sin(wing_angle)
        V = self.mesh.V.copy()
        V[self.mesh.wing] = V[self.mesh.wing] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T
        return V + pos


class Fragments:
    """The satellite after a hit: every face flies off on its own, tumbling and darkening."""

    def __init__(self, mesh, V, center, rng):
        F = len(V)
        self.mesh = mesh
        self.c = np.einsum("fk,fkd->fd", mesh.w, V)
        self.local = V - self.c[:, None]
        d = self.c - center
        self.vel = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6) * rng.uniform(2.5, 11, (F, 1)) + rng.normal(0, 1.6, (F, 3))
        a = rng.normal(size=(F, 3))
        self.axis = a / np.linalg.norm(a, axis=1, keepdims=True)
        self.omega = rng.uniform(-7, 7, F)
        self.parts = np.arange(F)

    def world(self, t):
        ang = self.omega * t
        c, s = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
        a = self.axis
        cross = np.zeros((len(a), 3, 3))
        cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
        cross -= cross.transpose(0, 2, 1)
        R = c * np.eye(3) + (1 - c) * np.einsum("fi,fj->fij", a, a) + s * cross
        V = np.einsum("fij,fkj->fki", R, self.local) + (self.c + self.vel * t)[:, None]
        heat = max(0.0, 1 - t * 2.5)                    # glowing orange right after the blast
        dim = max(0.3, 1 - 0.4 * t)
        hot = np.array([255, 150, 60.0]) * heat
        col = self.mesh.col * dim * (1 - heat) + hot
        back = np.where(self.mesh.has_back[:, None], self.mesh.back, self.mesh.col * 0.7) * dim * (1 - heat) + hot
        return V, col, back


FILL_TINT = np.array([0.65, 0.75, 1.0])


def mesh_polys(V, mesh, cam, sun, sun_on, col=None, back=None, fragments=False, fill=0.0):
    """Shade and project every face at once -> list of (screen points, rgb), far first."""
    col = mesh.col if col is None else col
    back = mesh.back if back is None else back
    has_back = np.ones(len(V), bool) if fragments else mesh.has_back
    vc = (V - cam.pos) @ cam.R.T
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    cent = np.einsum("fk,fkd->fd", mesh.w, V)
    view = cam.pos - cent
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    facing = np.einsum("fd,fd->f", n, view) >= 0
    n[~facing] *= -1
    rgb_base = np.where(facing[:, None], col, back)
    lam = np.clip(n @ sun, 0, None) * sun_on
    hv = sun + view
    hv /= np.linalg.norm(hv, axis=1, keepdims=True)
    spec = np.clip(np.einsum("fd,fd->f", n, hv), 0, None) ** mesh.spec_p * mesh.spec_k * sun_on * 255
    rgb = rgb_base * (0.11 + lam)[:, None] + rgb_base * np.clip(-n[:, 0], 0, None)[:, None] * EARTHSHINE + spec[:, None]
    if fill:   # soft cool light from the viewer's side, used when the Sun is hidden
        rgb += rgb_base * (fill * np.clip(np.einsum("fd,fd->f", n, view), 0, None))[:, None] * FILL_TINT
    np.clip(rgb, 0, 255, out=rgb)

    depth = np.einsum("fk,fk->f", mesh.w, vc[..., 2])
    if fragments:
        part, inner = np.arange(len(V)), np.zeros(len(V), bool)
    else:
        part, inner = mesh.part, mesh.sort_inner
    pdepth = (np.bincount(part, depth) / np.bincount(part))[part]
    key2 = np.where(inner, depth, -np.arange(len(V)) * 1e-6)
    ok = (vc[..., 2] > 0.3).all(1) & (facing | has_back)
    order = np.lexsort((-key2, -pdepth))
    z = vc[..., 2:3]
    pts = np.concatenate([cam.cx + cam.f * vc[..., :1] / z, cam.cy - cam.f * vc[..., 1:2] / z], -1)
    K = mesh.K
    return [(pts[i, :K[i]], rgb[i]) for i in order if ok[i]]


def poly_sprite(polys, size):
    """Polygons drawn with 2x supersampling onto their own small surface -> (surface, top-left) or None."""
    if not polys:
        return None
    allp = np.concatenate([p for p, _ in polys])
    sw, sh = size
    x0, y0 = np.floor(allp.min(0)).astype(int) - 2
    x1, y1 = np.ceil(allp.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, sw), min(y1, sh)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None
    ss = 2 if w * h < 350_000 else 1
    tmp = pygame.Surface((w * ss, h * ss), pygame.SRCALPHA)
    off = np.array([x0, y0])
    for pts, rgb in polys:
        pygame.draw.polygon(tmp, rgb, ((pts - off) * ss).tolist())
    if ss > 1:
        tmp = pygame.transform.smoothscale(tmp, (w, h))
    return tmp, (int(x0), int(y0))


def draw_polys(surf, polys):
    """Draw with 2x supersampling for smooth edges."""
    out = poly_sprite(polys, surf.get_size())
    if out is not None:
        surf.blit(*out)
