"""ORBIT-RL renderer.

Main view: a chase camera behind the satellite in the Hill frame, with a textured Earth below.
Threats are drawn on a compressed distance scale (true direction, distance shrunk logarithmically
beyond 15 m), so objects tens of kilometres away are visible and still arrive at the right moment.
Insets: a radar in the Hill frame (log range) and the Earth with the orbit. A HUD runs along the bottom.

In "human" mode each env step is drawn as SUB interpolated frames, so you can watch threats arrive.
"""
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pygame

from env.dynamics import MU, R_EARTH
from .earth import EarthTextures, EarthView, smoothstep
from .effects import FIRE, PLUME, SMOKE, SPARK, Particles, glow
from .satellite import Fragments, SatelliteModel, draw_polys, mesh_polys

W, H = 1280, 880          # fits a 1920 x 1080/1200 screen with the 460 px fleet panel beside it
SUB, FPS = 8, 32
SLOWMO = 3   # slow motion, used only when an impact can no longer be avoided
EARTH_WARP = 4.0       # main view: Earth turns this many times faster than simulation time
INSET_WARP = 60.0
FOV_DEG = 55
CAM_OFFSET = np.array([12.0, -13.0, 9.0])
CAM_LAG_M = 1.5           # the camera trails the satellite by at most this much, so it stays in view
PATH_S = 60               # seconds of the satellite's own path drawn behind it
LOOK_OFFSET = np.array([0.0, 0.0, -0.8])
OMEGA_E = 7.2921159e-5
EARTH_RES = (582, 400)    # W x H aspect, same pixel count (cost) as the old 640 x 360
RADAR = pygame.Rect(20, H - 272, 252, 252)
GLOBE = pygame.Rect(W - 282, 20, 262, 284)
R0 = 100.0
PULSE_FRAMES = 18
SUN_DAY = np.array([0.75, 0.3, 0.6])       # Sun direction in the Hill frame: high, over the satellite
SUN_NIGHT = np.array([-0.85, -0.3, 0.45])  # behind Earth: the satellite is in Earth's shadow
BUTTON = pygame.Rect(24, 84, 206, 34)
VIEW_BUTTON = pygame.Rect(24, 126, 206, 34)
# views the C key cycles through: (name, camera index); index k > 0 looks along threat_dirs[k - 1]
VIEWS = [("Chase", 0), ("Top down", 2), ("Front", 4), ("Behind", 3), ("Side", 6), ("Below", 1)]

C = {
    "text": (226, 232, 244), "dim": (150, 162, 186), "line": (60, 78, 108), "panel": (8, 14, 26, 175),
    "debris": (232, 163, 61), "meteoroid": (240, 92, 110), "hidden": (110, 122, 146),
    "sensor": (95, 211, 230), "safety": (168, 149, 255), "good": (120, 208, 138), "sat": (244, 246, 250),
    "plume": (255, 176, 74), "satellite": (150, 200, 255),
}


def _font(size):
    path = pygame.font.match_font("bahnschrift")   # DIN-style engineering face on Windows
    return pygame.font.Font(path, size) if path else pygame.font.SysFont(None, size + 4)


def _work_area():
    """Usable screen size in real pixels (taskbar excluded), and its top-left corner."""
    try:
        import ctypes
        from ctypes import wintypes
        r = wintypes.RECT()
        ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)    # SPI_GETWORKAREA
        return (r.right - r.left, r.bottom - r.top), (r.left, r.top)
    except (AttributeError, OSError):
        w, h = pygame.display.get_desktop_sizes()[0]
        return (w, h - 60), (0, 0)


_SHOWN = {"screen": None, "k": 1.0}         # set when the drawing is shrunk onto a smaller window


def open_window(size, caption):
    """Window for a size[0] x size[1] drawing. It opens at 1:1 in real screen pixels; on a screen too
    small for that, the drawing is made off screen and shrunk to fit (present() does it every frame,
    and events() hands back mouse positions in drawing pixels either way)."""
    try:                                       # real pixels: without this Windows enlarges the window
        import ctypes                          # by its display scaling (125 % = 1740 px drawn 2175 px wide)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    import os
    os.environ["SDL_VIDEO_CENTERED"] = "1"
    pygame.display.set_caption(caption)
    (aw, ah), _ = _work_area()
    k = min(1.0, aw / size[0], (ah - 40) / size[1])        # 40 px for the title bar
    if k > 0.995:
        _SHOWN.update(screen=None, k=1.0)
        return pygame.display.set_mode(size)
    # shortcut: CPU shrink each frame (a few ms); only small screens take this path
    screen = pygame.display.set_mode((int(size[0] * k), int(size[1] * k)))
    _SHOWN.update(screen=screen, k=k)
    return pygame.Surface(size)


def present(win):
    """Put the finished frame on the screen."""
    screen = _SHOWN["screen"]
    if screen is not None:
        pygame.transform.smoothscale(win, screen.get_size(), screen)
    pygame.display.flip()


def mouse_pos():
    x, y = pygame.mouse.get_pos()
    k = _SHOWN["k"]
    return int(x / k), int(y / k)


def events():
    """pygame.event.get() with mouse positions in drawing pixels."""
    k = _SHOWN["k"]
    out = pygame.event.get()
    if k == 1.0:
        return out
    return [pygame.event.Event(e.type, dict(e.dict, pos=(int(e.pos[0] / k), int(e.pos[1] / k))))
            if hasattr(e, "pos") else e for e in out]


def _fmt_dist(m):
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def impact_unavoidable(rel_p, rel_v, hard_radius, max_dv, dt):
    """True if no sequence of burns (max_dv per axis each step, any direction) can stop a hit.

    Straight-line relative motion; a burn at each remaining step boundary pushes the miss
    distance out by at most dv * time left, so the best possible miss is miss + sum of those.
    """
    vv = rel_v @ rel_v
    if vv < 1e-12:
        return False
    tca = -(rel_p @ rel_v) / vv
    if tca <= 0:
        return False
    miss = float(np.linalg.norm(rel_p + rel_v * tca))
    n = math.ceil(tca / dt)                      # burns still possible before closest approach
    reach = math.sqrt(3) * max_dv * sum(tca - k * dt for k in range(n))
    return miss + reach < hard_radius


def compress(rel):
    """Visual position for a true relative position: same direction, distance squeezed."""
    r = np.linalg.norm(rel, axis=-1, keepdims=True)
    d = np.where(r < 15, r, 15 + 14 * np.log(np.maximum(r, 15) / 15))
    return rel * (d / np.maximum(r, 1e-9))


class Camera:
    """Fixed orientation, placed at an offset from the satellite it follows."""

    def __init__(self, offset, look):
        self.f = (H / 2) / math.tan(math.radians(FOV_DEG / 2))
        self.cx, self.cy = W / 2, H / 2
        self.offset = np.asarray(offset, float)
        fwd = np.asarray(look, float) - self.offset
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [1.0, 0, 0] if abs(fwd[0]) < 0.9 else [0, 1.0, 0])
        right /= np.linalg.norm(right)
        self.R = np.array([right, np.cross(right, fwd), fwd])
        self.pos = self.offset.copy()

    def to_cam(self, p):
        return (np.asarray(p) - self.pos) @ self.R.T

    def project(self, pc):
        z = pc[..., 2]
        return np.stack([self.cx + self.f * pc[..., 0] / z, self.cy - self.f * pc[..., 1] / z], -1)


class Renderer:
    def __init__(self, env):
        self.env = env
        pygame.init()
        c = env.cfg
        self.window = None
        self.clock = pygame.time.Clock()
        self.surf = pygame.Surface((W, H))
        self.add = pygame.Surface((W, H))
        self.over = pygame.Surface((W, H), pygame.SRCALPHA)
        self.over_dirty = None
        self.f_small, self.f_body, self.f_label, self.f_big, self.f_huge = (
            _font(15), _font(17), _font(20), _font(36), _font(56))
        self.rng = np.random.default_rng(1)       # visuals only; never touches the env's RNG
        # camera 0 chases the satellite; the others look past it toward an incoming object (cut to on a close pass)
        dirs = [np.array(v, float) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
        dirs += [np.array([a, b, c]) / math.sqrt(3) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
        self.threat_dirs = np.array(dirs)
        lift = lambda f: (np.array([0, 1.0, 0]) if abs(f[0]) > 0.9 else np.array([1.0, 0, 0])) * 3.5
        self.cams = [Camera(CAM_OFFSET, LOOK_OFFSET)] + [Camera(-f * 16 + lift(f), f * 3) for f in dirs]
        self.view, self.view_choice = 0, 0
        self.views = list(VIEWS)
        self.cam = self.cams[0]
        self.model = SatelliteModel()
        self.particles = Particles()

        # orbit and lighting
        self.alt = c["altitude_km"] * 1e3
        self.r_orb = R_EARTH + self.alt
        self.n = math.sqrt(MU / self.r_orb ** 3)
        self.Ri = _rx(math.radians(c["inclination_deg"]))
        self.theta0 = math.radians(-15)          # start over Africa, heading north-east
        self.night, self.night_target = 0.0, 0.0   # 0 day, 1 night; toggled with N or the on-screen button

        # Earth seen by the main camera (fixed orientation, so ray hits are precomputed)
        tex = self.tex = EarthTextures()
        ew, eh = EARTH_RES
        px, py = np.meshgrid((np.arange(ew) + 0.5) * W / ew, (np.arange(eh) + 0.5) * H / eh)
        self.earths = []
        for cam in self.cams:
            right, up, fwd = cam.R
            rays = fwd + ((px - W / 2) / cam.f)[..., None] * right - ((py - H / 2) / cam.f)[..., None] * up
            rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
            self.earths.append(EarthView(tex, cam.offset, rays, (-self.r_orb, 0, 0), R_EARTH, 55e3 / R_EARTH))
        self.earth = self.earths[0]

        # Earth inset (orthographic, unit sphere)
        gs = 224
        self.g_scale = 96.0
        gx, gy = np.meshgrid((np.arange(gs) + 0.5 - gs / 2) / self.g_scale, -(np.arange(gs) + 0.5 - gs / 2) / self.g_scale)
        origins = np.stack([gx, gy, np.full_like(gx, 3.0)], -1)
        self.globe = EarthView(tex, origins, np.broadcast_to([0, 0, -1.0], origins.shape), (0, 0, 0), 1.0, 0.03)
        self.g_size = gs
        zo = self.Ri @ np.array([0, 0, 1.0])
        w = 0.5 * zo + 0.87 * (self.Ri @ np.array([math.cos(-0.6), math.sin(-0.6), 0]))
        w /= np.linalg.norm(w)
        upv = zo - (zo @ w) * w
        upv /= np.linalg.norm(upv)
        self.V = np.array([np.cross(upv, w), upv, w])
        N = 600
        self.deb_a = self.rng.uniform(1.03, 1.30, N)
        self.deb_inc = np.radians(self.rng.choice([51.6, 53, 70, 86, 97.5, 98.7], N) + self.rng.normal(0, 2, N))
        self.deb_raan = self.rng.uniform(0, 2 * math.pi, N)
        self.deb_u0 = self.rng.uniform(0, 2 * math.pi, N)

        # stars (fixed in inertial space)
        sd = self.rng.normal(size=(1600, 3))
        self.stars = sd / np.linalg.norm(sd, axis=1, keepdims=True)
        mag = self.rng.random(1600) ** 3
        self.star_col = (np.array([200, 210, 255]) * (0.25 + 0.75 * mag[:, None])).astype(np.uint8)

        self.globe_img, self.globe_frame = None, 0
        self.globe_cache, self.globe_cache_frame = None, -99
        # the Earth image of the next frame is rendered on a worker thread while this frame is drawn
        # (numpy and pygame release the GIL, so the two really overlap)
        self._pool = ThreadPoolExecutor(1)
        self._earth_next = None
        self._earth_last = None
        self._text_cache = {}
        self.vis_t = 0.0      # visual clock, keeps running across episodes so the Earth never jumps
        self.frame = 0
        t = c["threats"]
        self.r_max = max(t["debris_speed_kms"][1], t["meteoroid_speed_kms"][1]) * 1e3 * t["warning_time_s"]
        self.slow = False
        self.reset()

    def reset(self):
        self.particles.clear()
        self.trails: dict[int, dict] = {}
        self.shapes: dict[int, tuple] = {}
        self.prev_sat = None
        self.cam_target = self.env.sat[:3].copy()
        self.hist = deque(maxlen=PATH_S)          # the satellite's position at each past step
        self.explosion = None
        self._set_view(self.views[self.view_choice][1]) if hasattr(self, "cams") else None
        self.last_pulse_step = self.env.pulse_step
        self.pulse_frame0 = -999

    # ------------------------------------------------------------------ public
    def render(self, mode):
        env = self.env
        if mode == "rgb_array":
            self._frame(1.0, 1 / FPS, SUB)
            if env.collided and self.explosion is None:
                self._explode(1.0)
            self.prev_sat = env.sat[:3].copy()
            self.hist.append(self.prev_sat)
            return np.transpose(pygame.surfarray.array3d(self.surf), (1, 0, 2))

        if self.window is None:
            self.window = open_window((W, H), "ORBIT-RL")
        hit = env.collided and self.explosion is None
        a_hit, hitter = self._hit_fraction() if hit else (None, None)
        doomed = hitter if hit else (self._doomed() if env.steps > 0 else None)
        self.slow = doomed is not None
        self._set_view(self._view_for(doomed) if self.slow else self.views[self.view_choice][1])
        n_sub = 1 if env.steps == 0 else SUB * (SLOWMO if self.slow else 1)
        scale = SUB / n_sub if env.steps else 1.0
        for k in range(1, n_sub + 1):
            a = k / n_sub
            if a_hit is not None and a > a_hit:
                break
            self._frame(a, 1 / FPS, 1, scale)
            self._show()
        if a_hit is not None:
            self._explode(a_hit)
            self.slow = False
            for _ in range(int(2.6 * FPS)):
                self._frame(a_hit, 1 / FPS, 1)
                self._show()
        self.prev_sat = env.sat[:3].copy()
        self.hist.append(self.prev_sat)

    def handle_event(self, e):
        """N or the day/night button toggles the lighting; C or the view button cycles the camera.
        Returns True if the event was used."""
        click = e.type == pygame.MOUSEBUTTONDOWN and e.button == 1
        if (e.type == pygame.KEYDOWN and e.key == pygame.K_n) or (click and BUTTON.collidepoint(e.pos)):
            self.night_target = 1.0 - self.night_target
            return True
        if (e.type == pygame.KEYDOWN and e.key == pygame.K_c) or (click and VIEW_BUTTON.collidepoint(e.pos)):
            self.view_choice = (self.view_choice + 1) % len(self.views)
            if not self.slow:
                self._set_view(self.views[self.view_choice][1])
            return True
        return False

    def _sun(self):
        k = float(smoothstep(0, 1, self.night))
        s = SUN_DAY / np.linalg.norm(SUN_DAY) * (1 - k) + SUN_NIGHT / np.linalg.norm(SUN_NIGHT) * k
        return s / np.linalg.norm(s)

    def _doomed(self):
        """The object that will hit whatever the satellite does from now on, if there is one."""
        env, c = self.env, self.env.cfg
        for th in env.threats:
            if impact_unavoidable(th.pos - env.sat[:3], th.vel - env.sat[3:], c["sat_radius_m"] + th.radius,
                                  c["max_dv_per_step"], env.dt):
                return th
        return None

    def _view_for(self, th):
        """Threat camera looking toward where the object comes from, so it flies in past the satellite."""
        src = -th.vel / np.linalg.norm(th.vel)
        return 1 + int(np.argmax(self.threat_dirs @ src))

    def _set_view(self, k):
        if k != self.view:
            self.view, self.cam, self.earth = k, self.cams[k], self.earths[k]

    def close(self):
        self._pool.shutdown(wait=True)
        if self.window is not None:
            pygame.display.quit()
            self.window = None

    # ------------------------------------------------------------------ frame
    def _show(self):
        shake = (0, 0)
        if self.explosion is not None:
            amp = 14 * max(0.0, 1 - self.explosion["t"] / 0.8)
            shake = tuple(self.rng.normal(0, amp, 2).astype(int))
        if shake != (0, 0):
            self.window.fill((0, 0, 0))
        self.window.blit(self.surf, shake)
        pygame.event.pump()
        present(self.window)
        self.clock.tick(FPS)

    def _orbit_at(self, t, warp):
        """LVLH->ECI rotation and Earth rotation angle at visual time t."""
        return self.Ri @ _rz(self.n * t * warp), self.theta0 + OMEGA_E * t * warp

    def _orbit_frame(self, warp):
        return self._orbit_at(self.vis_t, warp)

    def _frame(self, alpha, dt, frames, scale=1.0):
        """One drawn frame. dt is real seconds per frame; scale < 1 is slow motion."""
        env = self.env
        self.frame += frames
        self.vis_t += env.dt / SUB * frames * scale
        step = (1 if self.night_target > self.night else -1) * dt * frames / 1.8
        self.night = float(np.clip(self.night + step, 0, 1)) if self.night != self.night_target else self.night
        if env.pulse_step != self.last_pulse_step:
            self.last_pulse_step, self.pulse_frame0 = env.pulse_step, self.frame

        prev = self.prev_sat if self.prev_sat is not None else env.sat[:3]
        sat = prev + (env.sat[:3] - prev) * alpha
        aim = self._cam_aim(sat, alpha)
        self.cam_target += (aim - self.cam_target) * min(1.0, 6.0 * dt)
        lag = self.cam_target - aim                 # a small lag shows the motion; it never loses the satellite
        n = float(np.linalg.norm(lag))
        if n > CAM_LAG_M:
            self.cam_target = aim + lag * (CAM_LAG_M / n)
        self.cam.pos = self.cam_target + self.cam.offset

        A, theta = self._orbit_frame(EARTH_WARP)
        sun = self._sun()
        # Earth's shadow: the satellite is eclipsed when the Sun is far enough below its horizon
        edge = -math.sqrt(1 - (R_EARTH / self.r_orb) ** 2)
        sun_on = float(smoothstep(edge - 0.04, edge + 0.04, sun[0]))
        fill = 0.32 * (1 - sun_on)               # soft light so the satellite stays readable at night

        # background: Earth + atmosphere, then stars where Earth is not
        bg = self._earth_image(A, theta, sun)
        self._prefetch_earth(env.dt / SUB * frames * scale, sun)
        self.surf.blit(bg, (0, 0))
        self._draw_stars(A)

        self.add.fill((0, 0, 0))
        if self.over_dirty is not None:           # the overlay only ever holds the pulse ring: clear just that
            self.over.fill((0, 0, 0, 0), self.over_dirty)
            self.over_dirty = None

        # threats sorted far to near, with the satellite drawn at its depth
        items = self._threat_items(alpha, sat)
        sat_z = float(self.cam.to_cam(sat)[2])
        self._draw_others(alpha, sat, sun, sun_on, fill, dt * frames * scale)
        self._draw_trails()
        self._draw_path(sat)
        self.markers, self.labels, self.late = [], [], []
        far = [it for it in items if it[1][2] >= sat_z]
        near = [it for it in items if it[1][2] < sat_z]
        for it in far:
            self._draw_threat(*it)

        wing = self._wing_angle(sun)
        if self.explosion is None:
            draw_polys(self.surf, mesh_polys(self.model.world(sat, wing), self.model.mesh, self.cam, sun, sun_on, fill=fill))
            self._thrust(sat, dt * frames * scale)
            self._nav_lights(sat)
        else:
            ex = self.explosion
            ex["t"] += dt * frames
            V, col, back = ex["frags"].world(ex["t"])
            draw_polys(self.surf, mesh_polys(V, self.model.mesh, self.cam, sun, sun_on, col, back, fragments=True, fill=fill))
        for it in near:
            self._draw_threat(*it)
        self._draw_markers()

        self.particles.update(dt * frames * (scale if self.explosion is None else 1.0))
        self.particles.draw(self.cam, self.add, self.surf)
        self._draw_explosion_light()
        self._draw_pulse(sat)
        lit = self.add.get_bounding_rect()          # additive light usually covers a small part of the screen
        if lit.width:
            self.surf.blit(self.add, lit, lit, special_flags=pygame.BLEND_ADD)
        for hot, rock, base in self.late:                    # meteoroid bodies, over their glow
            pygame.draw.polygon(self.surf, (255, 176, 90), hot)
            pygame.draw.polygon(self.surf, base, rock)
            pygame.draw.polygon(self.surf, base * 1.6, rock, 1)
        if self.over_dirty is not None:
            self.surf.blit(self.over, self.over_dirty, self.over_dirty)
        worst = self._draw_tracks(alpha, sat)

        self._draw_radar(sat, alpha, worst)
        self._draw_globe(sun)
        self._draw_hud(worst)

    def _history(self):
        """Past positions of the followed satellite, oldest first (Hill frame, m)."""
        return self.hist

    def _path_color(self):
        return C["satellite"]

    def _draw_path(self, sat):
        """Where the satellite has been in the last minute and where its station (home slot) is,
        on the same compressed scale as the threats, so you see how it moves while the camera follows it."""
        if self.explosion is not None:
            return
        col = np.array(self._path_color(), float)
        hist = list(self._history())
        if hist and np.linalg.norm(hist[-1] - sat) > 1e-3:
            hist.append(sat)
        if len(hist) >= 2:
            vis = sat + compress(np.array(hist) - sat)
            pc = self.cam.to_cam(vis)
            sp = self.cam.project(pc)
            n = len(vis)
            for i in range(1, n):
                if pc[i, 2] > 0.5 and pc[i - 1, 2] > 0.5:
                    k = i / n
                    pygame.draw.line(self.surf, (col * (0.25 + 0.75 * k)).astype(int), sp[i - 1], sp[i], 3 if k > 0.6 else 2)
        away = float(np.linalg.norm(sat))
        if away < 3.0:
            return
        home = sat + compress(-sat)
        pc = self.cam.to_cam(home)
        if pc[2] < 0.5:
            return
        x, y = self.cam.project(pc)
        if not (-50 < x < W + 50 and -50 < y < H + 50):
            return
        r = max(5, int(self.cam.f * 0.6 / pc[2]))
        pygame.draw.circle(self.surf, col.astype(int), (int(x), int(y)), r, 2)
        pygame.draw.line(self.surf, col.astype(int), (x - r - 5, y), (x + r + 5, y), 1)
        pygame.draw.line(self.surf, col.astype(int), (x, y - r - 5), (x, y + r + 5), 1)
        img = self.f_small.render("home slot", True, col.astype(int))
        self.surf.blit(img, img.get_rect(midleft=(x + r + 10, y)))

    def _cam_aim(self, sat, alpha):
        """Point the camera keeps centred (the followed satellite)."""
        return sat

    def _earth_bg(self, earth, M, sun):
        """Full-size background surface (Earth + glow), upscaled; runs on the worker thread."""
        img = earth.render(M, sun)
        bg = pygame.image.frombuffer(img.tobytes(), EARTH_RES, "RGB")
        return pygame.transform.smoothscale(bg, (W, H))

    def _earth_image(self, A, theta, sun):
        """This frame's Earth: the prefetched image if it was made for this camera, else render now.
        If the worker has not finished yet, the last image is shown once more rather than stalling the frame."""
        last = self._earth_last
        job = self._earth_next
        if job is not None:
            view, sun_used, fut = job
            if not fut.done() and last is not None and last[0] == self.view and self.frame - last[2] <= 2:
                return last[1]
            self._earth_next = None
            img = fut.result()
            if view == self.view and np.allclose(sun_used, sun, atol=0.02):
                self._earth_last = (self.view, img, self.frame)
                return img
        img = self._earth_bg(self.earth, _rz(-theta) @ A, sun)
        self._earth_last = (self.view, img, self.frame)
        return img

    def _prefetch_earth(self, dvis, sun):
        if self._earth_next is not None:           # the worker is still on the previous one
            return
        A, theta = self._orbit_at(self.vis_t + dvis, EARTH_WARP)
        self._earth_next = (self.view, sun.copy(),
                            self._pool.submit(self._earth_bg, self.earth, _rz(-theta) @ A, sun))

    # ------------------------------------------------------------------ scene pieces
    def _draw_others(self, alpha, sat, sun, sun_on, fill, dt):
        """Hook for subclasses: anything drawn behind the threats (the fleet app's other satellites)."""

    def _draw_stars(self, A):
        pc = (self.stars @ A) @ self.cam.R.T
        ok = pc[:, 2] > 0.05
        sp = self.cam.project(pc[ok]).astype(int)
        col = self.star_col[ok]
        inside = (sp[:, 0] >= 0) & (sp[:, 0] < W) & (sp[:, 1] >= 0) & (sp[:, 1] < H)
        sp, col = sp[inside], col[inside]
        ew, eh = EARTH_RES
        free = ~self.earth.mask[sp[:, 1] * eh // H, sp[:, 0] * ew // W]
        arr = pygame.surfarray.pixels3d(self.surf)
        col = np.minimum(col[free].astype(int) * (1 + 1.3 * self.night), 255).astype(np.uint8)
        arr[sp[free, 0], sp[free, 1]] = np.maximum(arr[sp[free, 0], sp[free, 1]], col)
        del arr

    def _threat_items(self, alpha, sat):
        env = self.env
        tracked = {tr.id for tr in env.tracks}
        out = []
        for th in env.threats:
            p = th.pos - th.vel * env.dt * (1 - alpha)
            vis = sat + compress(p - sat)
            tail = sat + compress(p - th.vel * (0.12 if th.kind == "meteoroid" else 0.06) - sat)
            tr = self.trails.setdefault(th.id, {"pts": deque(maxlen=40 if th.kind == "meteoroid" else 26),
                                                "kind": th.kind, "seen": 0})
            tr["pts"].append(vis)
            tr["seen"] = self.frame
            out.append((th, self.cam.to_cam(vis), self.cam.to_cam(tail), th.id in tracked, np.linalg.norm(p - sat)))
        return out

    def _draw_trails(self):
        """Fading paths behind every object; they linger briefly after it has gone past."""
        for tid in list(self.trails):
            tr = self.trails[tid]
            if tr["seen"] != self.frame:                 # object gone: let the trail shrink away
                for _ in range(2):
                    if tr["pts"]:
                        tr["pts"].popleft()
                if not tr["pts"]:
                    del self.trails[tid]
                    continue
            pts = list(tr["pts"])
            if len(pts) < 2:
                continue
            pc = self.cam.to_cam(np.array(pts))
            sp = self.cam.project(pc)
            base = np.array((255, 150, 110) if tr["kind"] == "meteoroid" else C["debris"], float)
            n = len(pts)
            for i in range(1, n):
                if pc[i, 2] > 0.5 and pc[i - 1, 2] > 0.5:
                    k = i / n
                    w = 3 if tr["kind"] == "meteoroid" and k > 0.6 else 1 + (k > 0.7)
                    pygame.draw.line(self.add, base * k * 0.8, sp[i - 1], sp[i], w)

    def _nav_lights(self, sat):
        """Red and green wingtip lights and a white strobe, much easier to spot at night."""
        k = 0.35 + 0.65 * self.night
        t = self.vis_t * 1.0 + self.frame / FPS
        for off, col, on in (((0, 0, 6.15), (255, 60, 60), math.sin(t * 6) > -0.3),
                             ((0, 0, -6.15), (60, 255, 110), math.sin(t * 6) > -0.3),
                             ((1.62, 0.45, -0.45), (255, 255, 255), (self.frame % 48) < 3)):
            if not on:
                continue
            pc = self.cam.to_cam(sat + np.array(off))
            if pc[2] > 0.5:
                p = self.cam.project(pc)
                glow(self.add, p, 34 * k + 6, tuple(int(c * k) for c in col))
                pygame.draw.circle(self.surf, col, p, 2)

    def _draw_markers(self):
        """Arrows on the screen edge for tracked objects out of view; nearby arrows merge into one."""
        placed = []   # [tip, d, col, dist, count]
        for dist, pc, col in sorted(self.markers, key=lambda m: m[0]):
            d = np.array([pc[0], -pc[1]]) * (1 if pc[2] > 0 else -1)
            n = float(np.hypot(*d))
            if n < 1e-9:
                continue
            d /= n
            m = 46
            k = min((W / 2 - m) / abs(d[0]) if abs(d[0]) > 1e-6 else 1e9,
                    (H / 2 - m) / abs(d[1]) if abs(d[1]) > 1e-6 else 1e9)
            tip = np.array([W / 2, H / 2]) + d * k
            for pl in placed:
                if np.hypot(*(pl[0] - tip)) < 40:
                    pl[4] += 1
                    break
            else:
                placed.append([tip, d, col, dist, 1])
        for tip, d, col, dist, count in placed:
            p = np.array([-d[1], d[0]])
            pygame.draw.polygon(self.surf, col, [tip, tip - d * 14 + p * 7, tip - d * 14 - p * 7])
            label = _fmt_dist(dist) + (f"  +{count - 1}" if count > 1 else "")
            img = self.f_small.render(label, True, col)
            c = tip - d * (34 + img.get_width() * 0.3)
            self.surf.blit(img, (c[0] - img.get_width() / 2, c[1] - img.get_height() / 2))

    def _draw_threat(self, th, pc, tc, tracked, dist):
        if th.kind == "satellite":                 # another spacecraft crossing our orbit: draw the spacecraft
            if pc[2] > 1.0:
                v = self.cam.pos + pc @ self.cam.R
                draw_polys(self.surf, mesh_polys(self.model.world(v, 0.0), self.model.mesh, self.cam,
                                                 self._sun(), 1.0, fill=0.3))
            elif tracked:
                self.markers.append((dist, pc, C["satellite"]))
            return
        x, y = self.cam.project(pc) if pc[2] > 0.5 else (-1e9, -1e9)
        if not (-60 < x < W + 60 and -60 < y < H + 60):
            if tracked:
                self.markers.append((dist, pc, C[th.kind]))
            return
        # drawn far larger than true size (mm to cm objects would be invisible) so you can follow them
        meteor = th.kind == "meteoroid"
        size = 2.4 if meteor else 0.9 + 3 * th.radius
        r = float(np.clip(self.cam.f * size / pc[2], 10.0 if meteor else 4.0, 50.0 if meteor else 34.0))
        heading = np.array([1.0, 0.0])
        if tc[2] > 0.5:
            tx, ty = self.cam.project(tc)
            if np.hypot(x - tx, y - ty) > 1e-3:
                heading = np.array([x - tx, y - ty]) / np.hypot(x - tx, y - ty)
            col = np.array((255, 140, 70) if meteor else C["debris"], float)
            wmax = 10 if meteor else 5
            for k in range(4):                       # fading streak behind the object
                a0, a1 = k / 4, (k + 1) / 4
                p0 = (x + (tx - x) * a0, y + (ty - y) * a0)
                p1 = (x + (tx - x) * a1, y + (ty - y) * a1)
                pygame.draw.line(self.add, col * (0.85 - 0.2 * k), p0, p1, int(np.clip(r * (1.1 - 0.25 * k), 1, wmax)))
        shape = self.shapes.get(th.id)
        if shape is None:
            k = self.rng.integers(9, 12) if meteor else self.rng.integers(5, 9)
            ang = np.sort(self.rng.uniform(0, 2 * math.pi, k))
            rad = self.rng.uniform(0.72, 1.0, k) if meteor else self.rng.uniform(0.55, 1.0, k)
            base = np.array((78, 64, 56) if meteor else
                            [(150, 150, 156), (96, 96, 104), (196, 152, 70), (205, 205, 212)][self.rng.integers(4)], float)
            shape = self.shapes[th.id] = (ang, rad, base, self.rng.uniform(-1.5, 1.5) if meteor else self.rng.uniform(-4, 4))
        ang, rad, base, spin = shape
        a = ang + spin * self.vis_t
        outline = np.stack([np.cos(a) * rad, np.sin(a) * rad], 1)
        if meteor:
            glow(self.add, (x, y), r * 5.5, (210, 100, 45))          # fiery halo
            glow(self.add, (x + heading[0] * r * 0.6, y + heading[1] * r * 0.6), r * 2.4, (255, 190, 120))
            hot = np.array([x, y]) + heading * r * 0.12 + outline * r * 1.05
            # dark rock shifted back from the heading leaves a glowing crescent on the leading edge;
            # drawn after the glow layer so the rock stays visible
            rock = np.array([x, y]) - heading * r * 0.22 + outline * r * 0.92
            self.late.append((hot, rock, base))
        else:
            glow(self.add, (x, y), max(18, r * 4), (200, 190, 170))   # sunlit glint, visible from far
            pts = np.array([x, y]) + outline * r
            pygame.draw.polygon(self.surf, base, pts)
            pygame.draw.polygon(self.surf, base * 0.55, pts, 1)
        if tracked:
            b, L = r + 7, 5
            col = C["sensor"]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                cx, cy = x + sx * b, y + sy * b
                pygame.draw.line(self.surf, col, (cx, cy), (cx - sx * L, cy), 1)
                pygame.draw.line(self.surf, col, (cx, cy), (cx, cy - sy * L), 1)
            img = self.f_small.render(_fmt_dist(dist), True, col)
            rect = img.get_rect(topleft=(x + b + 3, y + b - 6))
            if rect.collidelist(self.labels) < 0:          # skip labels that would overlap another
                self.labels.append(rect)
                self.surf.blit(img, rect)

    def _draw_tracks(self, alpha, sat):
        """Dotted predicted path to the closest approach for tracked threats; returns the worst one."""
        env = self.env
        worst = None
        ax, ay, _ = env.cfg["safety_ellipsoid_m"]
        for tr in env.tracks:
            p = tr.pos - tr.vel * env.dt * (1 - alpha)
            rel, vrel = p - sat, tr.vel - env.sat[3:]
            tca = -(rel @ vrel) / max(vrel @ vrel, 1e-9)
            if tca <= 0:
                continue
            miss = float(np.linalg.norm(rel + vrel * tca))
            if worst is None or miss < worst[0]:
                worst = (miss, tca)
            if miss > 2000:
                continue
            col = C["meteoroid"] if miss < min(ax, ay) else C["sensor"]
            pts = sat + compress(rel[None] + vrel[None] * np.linspace(0, tca, 14)[:, None])
            pc = self.cam.to_cam(pts)
            for q, z in zip(self.cam.project(pc), pc[:, 2]):
                if z > 0.5:
                    pygame.draw.circle(self.surf, col, q, 1.5)
        return worst

    def _thrust(self, sat, dt, dv=None, density=1.0):
        env = self.env
        dv = env.last_dv if dv is None else dv
        max_dv = env.cfg["max_dv_per_step"]
        for k in range(3):
            if abs(dv[k]) < 1e-6:
                continue
            exit_, axis = self.model.nozzle_exit((k, -1 if dv[k] > 0 else 1))
            power = min(1.0, abs(dv[k]) / max_dv)
            n = int((8 + 16 * power) * dt * FPS * density)
            jitter = self.rng.normal(0, 0.07, (n, 3))
            vel = (axis + jitter) * self.rng.uniform(10, 16, (n, 1))
            self.particles.emit(sat + exit_, vel, self.rng.uniform(0.15, 0.4, n), 0.08, 0.3 + 0.2 * power, PLUME, drag=0.3)
            # bright core flame right at the nozzle
            p0 = self.cam.to_cam(sat + exit_)
            p1 = self.cam.to_cam(sat + exit_ + axis * (0.8 + 0.9 * power) * self.rng.uniform(0.85, 1.15))
            if p0[2] > 0.5 and p1[2] > 0.5:
                a, b = self.cam.project(p0), self.cam.project(p1)
                d = b - a
                perp = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
                wpx = self.cam.f * 0.13 / p0[2]
                pygame.draw.polygon(self.add, (255, 190, 110), [a + perp * wpx, b, a - perp * wpx])
                pygame.draw.polygon(self.add, (120, 150, 255), [a + perp * wpx * 0.45, a + d * 0.55, a - perp * wpx * 0.45])
                glow(self.add, a, wpx * 7, (255, 200, 140))

    def _wing_angle(self, sun):
        # visual choice: wings turn about z between the Sun and the camera so they read as panels
        off = self.cam.offset[:2]
        d = sun[:2] / (np.linalg.norm(sun[:2]) + 1e-9) + 1.5 * off / (np.linalg.norm(off) + 1e-9)
        return math.atan2(d[1], d[0])

    def _hit_fraction(self):
        """(fraction of the last step at which the hit happened, the object that hit)."""
        env = self.env
        prev = self.prev_sat if self.prev_sat is not None else env.sat[:3]
        best, a_hit, who = np.inf, 1.0, None
        for th in env.threats:
            r0, r1 = th.pos - th.vel * env.dt - prev, th.pos - env.sat[:3]
            d = r1 - r0
            u = float(np.clip(-(r0 @ d) / max(d @ d, 1e-12), 0, 1))
            m = float(np.linalg.norm(r0 + u * d))
            if m < best:
                best, a_hit, who = m, u, th
        return a_hit, who

    def _explode(self, alpha):
        env = self.env
        prev = self.prev_sat if self.prev_sat is not None else env.sat[:3]
        c = prev + (env.sat[:3] - prev) * alpha
        V = self.model.world(c, self._wing_angle(self._sun()))
        self.explosion = {"t": 0.0, "pos": c, "frags": Fragments(self.model.mesh, V, c, self.rng)}
        d = self.rng.normal(size=(320, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.particles.emit(c, d[:260] * self.rng.uniform(1, 13, (260, 1)), self.rng.uniform(0.8, 2.2, 260), 0.4, 2.8, FIRE, drag=1.4)
        self.particles.emit(c, d[260:] * self.rng.uniform(1, 4, (60, 1)), self.rng.uniform(2.5, 4.5, 60), 1.0, 5.0, SMOKE, drag=0.5)
        s = self.rng.normal(size=(160, 3))
        s /= np.linalg.norm(s, axis=1, keepdims=True)
        self.particles.emit(c, s * self.rng.uniform(18, 45, (160, 1)), self.rng.uniform(0.4, 1.1, 160), 0.05, 0.05, SPARK)

    def _draw_explosion_light(self):
        ex = self.explosion
        if ex is None:
            return
        t = ex["t"]
        pc = self.cam.to_cam(ex["pos"])
        if pc[2] <= 0.5:
            return
        p = self.cam.project(pc)
        flash = max(0.0, 1 - t / 0.35)
        if flash > 0:
            glow(self.add, p, 520 * (0.6 + flash), (255, 240, 210))
            self.add.fill((int(150 * flash),) * 3, special_flags=pygame.BLEND_ADD)
        ring = self.cam.f * (2 + 38 * t) / pc[2]
        fade = max(0.0, 1 - t / 1.2)
        if fade > 0:
            pygame.draw.circle(self.add, (int(140 * fade), int(190 * fade), int(255 * fade)), p, ring, 3)
        if t > 0.5:
            a = int(255 * min(1.0, (t - 0.5) / 0.4))
            img = self.f_huge.render("Satellite destroyed", True, (255, 255, 255))
            img.set_alpha(a)
            self.surf.blit(img, (W / 2 - img.get_width() / 2, 150))

    def _draw_pulse(self, sat):
        age = self.frame - self.pulse_frame0
        if not (0 <= age < PULSE_FRAMES):
            return
        frac = age / PULSE_FRAMES
        R = float(compress(np.array([self.env.cfg["sensor_range_m"], 0, 0]))[0]) * frac ** 1.5
        pc = self.cam.to_cam(sat)
        dist = float(np.linalg.norm(self.cam.offset))
        if R < dist * 0.9 and pc[2] > 0.5:
            p = self.cam.project(pc)
            rp = self.cam.f * R / pc[2]
            a = 1 - frac
            r1 = pygame.draw.circle(self.over, (*C["sensor"], int(30 * a)), p, rp)
            r2 = pygame.draw.circle(self.over, (*C["sensor"], int(220 * a)), p, rp, 3)
            self.over_dirty = r1.union(r2).clip(self.over.get_rect())
        else:                       # the wave has passed the camera: brief cyan wash
            a = max(0.0, 1 - frac) * 0.5
            self.add.fill((int(20 * a), int(60 * a), int(70 * a)), special_flags=pygame.BLEND_ADD)

    # ------------------------------------------------------------------ insets
    def _panel(self, rect, title, sub=None):
        pygame.draw.rect(self.surf, (8, 14, 26), rect, border_radius=10)
        pygame.draw.rect(self.surf, C["line"], rect, 1, border_radius=10)
        self._text(title, (rect.left + 12, rect.top + 8), self.f_body, C["text"])
        if sub:
            self._text(sub, (rect.left + 12, rect.top + 28), self.f_small, C["dim"])

    def _rscale(self, r, R):
        return R * math.log1p(r / R0) / math.log1p(self.r_max / R0)

    def _radar_pt(self, p, ctr, R):
        r = float(np.linalg.norm(p))
        planar = math.hypot(p[0], p[1])
        if r < 1e-6:
            return ctr
        k = self._rscale(r, R) / (planar if planar > 1e-6 else r)
        return (ctr[0] + p[1] * k, ctr[1] - p[0] * k) if planar > 1e-6 else (ctr[0], ctr[1] - self._rscale(r, R))

    def _draw_radar(self, sat, alpha, worst):
        env, s = self.env, self.surf
        self._panel(RADAR, "Radar", "Hill frame, log range")
        ctr = (RADAR.centerx, RADAR.centery + 12)
        R = 100
        for r in (R0, 1e3, 1e4, 1e5):
            pygame.draw.circle(s, C["line"], ctr, self._rscale(r, R), 1)
        pygame.draw.circle(s, C["sensor"], ctr, self._rscale(env.cfg["sensor_range_m"], R), 1)
        self._text("1 km", (ctr[0] + self._rscale(1e3, R) * 0.71 + 2, ctr[1] - self._rscale(1e3, R) * 0.71 - 12), self.f_small, C["dim"])
        self._text("100 km", (ctr[0] + self._rscale(1e5, R) * 0.71 + 2, ctr[1] - self._rscale(1e5, R) * 0.71 - 12), self.f_small, C["dim"])
        age = self.frame - self.pulse_frame0
        if 0 <= age < PULSE_FRAMES:
            pygame.draw.circle(s, C["sensor"], ctr, self._rscale(env.cfg["sensor_range_m"], R) * age / PULSE_FRAMES, 2)
        ax, ay, _ = env.cfg["safety_ellipsoid_m"]
        pts = [self._radar_pt(np.array([ax * math.sin(t), ay * math.cos(t), 0]), ctr, R)
               for t in np.linspace(0, 2 * math.pi, 48)]
        pygame.draw.polygon(s, C["safety"], pts, 1)
        tracked = {tr.id for tr in env.tracks}
        for th in env.threats:
            p = th.pos - th.vel * env.dt * (1 - alpha) - sat
            q = self._radar_pt(p, ctr, R)
            col = C[th.kind] if th.id in tracked else C["hidden"]
            q2 = self._radar_pt(p + th.vel * 0.3, ctr, R)
            d = np.subtract(q2, q)
            n = float(np.hypot(*d)) or 1.0
            pygame.draw.line(s, col, q, (q[0] + d[0] / n * 9, q[1] + d[1] / n * 9), 1)
            pygame.draw.circle(s, col, q, 3, 0 if th.id in tracked else 1)
        pygame.draw.circle(s, C["sat"], ctr, 3)
        if worst:
            miss, tca = worst
            col = C["meteoroid"] if miss < min(ax, ay) else C["dim"]
            self._text(f"Next pass {_fmt_dist(miss)} in {tca:.1f} s", (RADAR.left + 12, RADAR.bottom - 22), self.f_small, col)

    def _draw_globe(self, sun_lvlh):
        """The Earth inset changes slowly: redrawn every 4th frame, reused in between."""
        if self.globe_cache is not None and 0 <= self.frame - self.globe_cache_frame < 4:
            self.surf.blit(self.globe_cache, GLOBE)
            return
        self._draw_globe_now(sun_lvlh)
        self.globe_cache = self.surf.subsurface(GLOBE).copy()
        self.globe_cache_frame = self.frame

    def _draw_globe_now(self, sun_lvlh):
        self._panel(GLOBE, "Orbit", f"{self.env.cfg['altitude_km']} km, {self.env.cfg['inclination_deg']}°, time ×60")
        A, theta = self._orbit_frame(INSET_WARP)
        V = self.V
        if self.globe_img is None or self.frame - self.globe_frame >= 8:   # slow-moving: re-render every 8th frame
            img = self.globe.render(_rz(-theta) @ V.T, V @ (A @ sun_lvlh))
            self.globe_img = pygame.image.frombytes(img.tobytes(), (self.g_size, self.g_size), "RGB")
            self.globe_frame = self.frame
        ox, oy = GLOBE.left + (GLOBE.width - self.g_size) // 2, GLOBE.top + 50
        self.surf.blit(self.globe_img, (ox, oy))
        ctr = np.array([ox + self.g_size / 2, oy + self.g_size / 2])

        def proj(P):
            Q = P @ V.T
            xy = ctr + np.stack([Q[:, 0], -Q[:, 1]], 1) * self.g_scale
            hidden = (Q[:, 2] < 0) & (Q[:, 0] ** 2 + Q[:, 1] ** 2 < 1)
            return xy, hidden, Q[:, 2] >= 0

        u = self.deb_u0 + self.n * self.deb_a ** -1.5 * self.vis_t * INSET_WARP
        cu, su = np.cos(u), np.sin(u)
        x, y, z = cu, su * np.cos(self.deb_inc), su * np.sin(self.deb_inc)
        cr, sr = np.cos(self.deb_raan), np.sin(self.deb_raan)
        P = self.deb_a[:, None] * np.stack([cr * x - sr * y, sr * x + cr * y, z], 1)
        xy, hid, _ = proj(P)
        for (px, py), h in zip(xy, hid):
            if not h:
                self.surf.set_at((int(px), int(py)), C["debris"])
        uu = np.linspace(0, 2 * math.pi, 160)
        orb = (self.r_orb / R_EARTH) * (self.Ri @ np.stack([np.cos(uu), np.sin(uu), np.zeros_like(uu)])).T
        oxy, ohid, ofront = proj(orb)
        for i in range(1, len(uu)):
            if not (ohid[i] or ohid[i - 1]):
                pygame.draw.line(self.surf, C["safety"] if ofront[i] else (90, 80, 140), oxy[i - 1], oxy[i], 2 if ofront[i] else 1)
        sp, sh, _ = proj(((self.r_orb / R_EARTH) * A[:, 0])[None])
        if not sh[0]:
            pygame.draw.circle(self.surf, C["sat"], sp[0], 4)
            ring = 7 + (self.frame % 32) * 0.4
            pygame.draw.circle(self.surf, C["sat"], sp[0], ring, 1)

    # ------------------------------------------------------------------ HUD
    def _draw_hud(self, worst):
        env, s = self.env, self.surf
        title, sub = self._clock_text()
        self._text(title, (24, 16), self.f_big, C["text"])
        self._text(sub, (26, 58), self.f_small, C["dim"])

        bar = pygame.Rect(RADAR.right + 16, H - 96, W - RADAR.right - 36, 76)
        pygame.draw.rect(s, (8, 14, 26), bar, border_radius=10)
        pygame.draw.rect(s, C["line"], bar, 1, border_radius=10)
        L, T = bar.left + 16, bar.top + 12
        frac = env.fuel / env.cfg["fuel_kg"]
        col = C["good"] if frac > 0.4 else C["debris"] if frac > 0.15 else C["meteoroid"]
        self._text("Fuel", (L, T), self.f_body, C["dim"])
        pygame.draw.rect(s, C["line"], (L + 44, T + 3, 200, 14), 1, border_radius=3)
        pygame.draw.rect(s, col, (L + 46, T + 5, int(196 * frac), 10), border_radius=2)
        self._text(f"{env.fuel:.2f} kg", (L + 254, T), self.f_body, C["text"])
        self._text(f"Δv used {env.dv_used:.2f} m/s", (L, T + 28), self.f_body, C["text"])
        a, dv = env.last_action, env.last_dv
        burning = np.linalg.norm(dv) > 1e-6
        x2 = L + 340
        self._text("Last action", (x2, T), self.f_body, C["dim"])
        self._text((f"burn {np.linalg.norm(dv):.2f} m/s" if burning else "coast")
                   + (", pulse" if a[3] > 0 else ""), (x2 + 100, T), self.f_body, C["plume"] if burning else C["text"])
        self._text("Reward", (x2, T + 28), self.f_body, C["dim"])
        self._text(f"{env.last_reward:+.3f}  (total {env.total_reward:+.2f})", (x2 + 100, T + 28), self.f_body, C["text"])
        x3 = x2 + 330
        self._text("Threats", (x3, T), self.f_body, C["dim"])
        self._text(f"{len(env.threats)} near, {len(env.tracks)} tracked", (x3 + 74, T), self.f_body, C["text"])
        self._text("Pulses", (x3, T + 28), self.f_body, C["dim"])
        self._text(str(env.pulses), (x3 + 74, T + 28), self.f_body, C["text"])

        self._draw_button()
        if self.slow:
            img = self.f_label.render(f"Impact unavoidable, slow motion {SLOWMO}×", True, (255, 220, 225))
            r = img.get_rect(midtop=(W / 2, 64)).inflate(28, 14)
            pygame.draw.rect(s, (60, 10, 20), r, border_radius=8)
            pygame.draw.rect(s, C["meteoroid"], r, 1, border_radius=8)
            s.blit(img, img.get_rect(center=r.center))

        ax, ay, _ = env.cfg["safety_ellipsoid_m"]
        if worst and worst[0] < min(ax, ay) and worst[1] < 15 and self.explosion is None:
            on = (self.frame // 6) % 2 == 0
            img = self.f_label.render(f"Collision risk: {_fmt_dist(worst[0])} pass in {worst[1]:.1f} s", True,
                                      C["meteoroid"] if on else (255, 200, 205))
            r = img.get_rect(midtop=(W / 2, 20)).inflate(28, 14)
            pygame.draw.rect(s, (60, 10, 20), r, border_radius=8)
            pygame.draw.rect(s, C["meteoroid"], r, 1, border_radius=8)
            s.blit(img, img.get_rect(center=r.center))

    def _clock_text(self):
        m, sec = divmod(int(self.env.t), 60)
        return f"T+{m:02d}:{sec:02d}", f"Step {self.env.steps} of {self.env.cfg['max_steps']}.  Earth sped up {EARTH_WARP:.0f}×"

    def _draw_button(self):
        s = self.surf
        to_night = self.night_target < 0.5
        mouse = self._mouse()
        self._draw_view_button(VIEW_BUTTON.collidepoint(mouse))
        hover = BUTTON.collidepoint(mouse)
        pygame.draw.rect(s, (22, 34, 58) if hover else (8, 14, 26), BUTTON, border_radius=8)
        pygame.draw.rect(s, C["sensor"] if hover else C["line"], BUTTON, 1, border_radius=8)
        cx, cy = BUTTON.left + 20, BUTTON.centery
        if to_night:      # moon icon: a disc with a bite out of it
            pygame.draw.circle(s, (220, 226, 255), (cx, cy), 8)
            pygame.draw.circle(s, (22, 34, 58) if hover else (8, 14, 26), (cx + 4, cy - 3), 7)
        else:             # sun icon
            pygame.draw.circle(s, (255, 214, 110), (cx, cy), 5)
            for a in range(8):
                d = np.array([math.cos(a * math.pi / 4), math.sin(a * math.pi / 4)])
                pygame.draw.line(s, (255, 214, 110), (cx, cy) + d * 7, (cx, cy) + d * 10, 2)
        self._text("Switch to night" if to_night else "Switch to day", (BUTTON.left + 38, BUTTON.top + 8), self.f_body, C["text"])
        key = pygame.Rect(BUTTON.right - 26, BUTTON.top + 8, 18, 18)
        pygame.draw.rect(s, C["line"], key, 1, border_radius=4)
        self._text("N", (key.left + 5, key.top + 1), self.f_small, C["dim"])

    def _mouse(self):
        """Mouse position in main-view coordinates."""
        return mouse_pos() if pygame.display.get_init() and self.window else (-1, -1)

    def _draw_view_button(self, hover):
        s, r = self.surf, VIEW_BUTTON
        pygame.draw.rect(s, (22, 34, 58) if hover else (8, 14, 26), r, border_radius=8)
        pygame.draw.rect(s, C["sensor"] if hover else C["line"], r, 1, border_radius=8)
        cx, cy = r.left + 20, r.centery                      # camera icon
        pygame.draw.rect(s, (220, 226, 255), (cx - 9, cy - 6, 15, 12), 2, border_radius=2)
        pygame.draw.polygon(s, (220, 226, 255), [(cx + 6, cy - 2), (cx + 11, cy - 5), (cx + 11, cy + 5), (cx + 6, cy + 2)])
        self._text(f"View: {self.views[self.view_choice][0]}", (r.left + 38, r.top + 8), self.f_body, C["text"])
        key = pygame.Rect(r.right - 26, r.top + 8, 18, 18)
        pygame.draw.rect(s, C["line"], key, 1, border_radius=4)
        self._text("C", (key.left + 5, key.top + 1), self.f_small, C["dim"])

    def _text(self, txt, pos, font, col, surf=None):
        """Rendered text is cached: most HUD strings repeat from frame to frame."""
        key = (txt, id(font), tuple(col))
        img = self._text_cache.get(key)
        if img is None:
            if len(self._text_cache) > 3000:
                self._text_cache.clear()
            img = self._text_cache[key] = font.render(txt, True, col)
        (self.surf if surf is None else surf).blit(img, pos)
        return img.get_width()
