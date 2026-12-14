"""Fleet view: the main 3D view follows one satellite of the fleet, an orbit map shows every
satellite's own orbit around the Earth, and a panel on the left explains every decision (XAI).
Used by app.py.

Main view (right, 1280 x 720): Member 1's renderer centred on the followed satellite, with the
Earth turning below along that satellite's own orbit. Teammates appear when their orbit brings
them close (they cross at several km/s) with their name tag, like any other object the radar sees.
The orbit inset (top right) shows all orbits and where each satellite is; O or a click on it opens
a large orbit map. Panel (left, 420 x 720): the fleet roster, the "why did it do that" card for the
followed satellite (what-if table, SHAP bars, the rule it follows), and the mission log.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pygame

from env.dynamics import R_EARTH
from fleet.common import SAT_ID0
from .earth import EarthView
from .effects import FIRE, SMOKE, SPARK
from .renderer import (BUTTON, C, FPS, GLOBE, H, OMEGA_E, PATH_S, SLOWMO, SUB, VIEW_BUTTON, VIEWS, W, Renderer, _font,
                       _rz, mouse_pos, open_window, present)
from .satellite import draw_polys, mesh_polys

PANEL_W = 460
MAP = pygame.Rect(W // 2 - 250, 58, 600, 712)          # large orbit map: below the banner, right of the clock
BTN = lambda k: pygame.Rect(24, 168 + 42 * k, 206, 34)
LAUNCH_BUTTON, STORM_BUTTON, SHARE_BUTTON, PULSE_BUTTON = BTN(0), BTN(1), BTN(2), BTN(3)
PREV_BUTTON = pygame.Rect(24, 168 + 42 * 4, 34, 34)          # satellite switcher: < name >, then one chip each
NEXT_BUTTON = pygame.Rect(24 + 206 - 34, 168 + 42 * 4, 34, 34)
ORBIT_BUTTON = BTN(5)


def CHIP(k):
    return pygame.Rect(24 + 26 * k, 168 + 42 * 4 + 40, 22, 22)
INK = (226, 232, 244)
DIM = (140, 152, 178)
LINE = (44, 58, 84)
BG = (7, 11, 21)
ROSE = (240, 92, 110)
GOOD = (120, 208, 138)
AMBER = (232, 163, 61)


def wrap(font, text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.size(t)[0] <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class FleetRenderer(Renderer):
    def __init__(self, app):
        self.app = app
        super().__init__(app.world.bases[app.focus])
        self.panel = pygame.Surface((PANEL_W, H))
        self.prev_world = None
        self.fx = {}                     # per other satellite: pulse frame, last pulse step
        self.booms = set()               # satellites to blow up at their next drawn position
        self.tags = []
        self.f_tag = _font(15)
        self.p_small, self.p_body, self.p_head, self.p_title = _font(15), _font(17), _font(19), _font(22)
        self.recorder = None
        self.sprites = {}                # teammates are redrawn every few frames and moved in between
        self.show_map = False
        self.paths = [deque(maxlen=PATH_S) for _ in range(app.world.n)]   # every satellite's recent path
        self.big_globe = None            # made the first time the large map opens
        self.views = list(VIEWS)
        self.view_choice = 0
        self._set_view(self.views[0][1])

    # ---------------------------------------------------------------- focus and ticks
    def set_focus(self, k):
        self.env = self.app.world.bases[k]
        self.reset()
        self.cam_target = self.env.sat[:3].copy()

    def tick(self):
        """Draw the tick that was just simulated (slow motion and explosion handled by the base class)."""
        w = self.app.world
        self.vis_t = w.t if self.app.paused else w.t - w.dt    # the frames of this tick run from t - dt to t
        if self.window is None:
            self.window = open_window((PANEL_W + W, H), "ORBIT-RL  |  fleet of RL agents with explanations")
        self._draw_panel()
        if self.app.paused:
            self._frame(1.0, 1 / FPS, 1, 0.0)
            self._show()
        else:
            self._play_tick()
            for j, path in enumerate(self.paths):     # kept for all, so a newly followed one shows its path at once
                if self.app.dead[j]:
                    path.clear()
                else:
                    path.append(self.app.world.bases[j].sat[:3].copy())
        self.prev_world = np.array([self.app.world.world_pos(j) for j in range(self.app.world.n)])

    def _play_tick(self):
        """SUB frames per tick; slow motion only when the followed satellite cannot escape any more."""
        env, app = self.env, self.app
        hit = env.collided and self.explosion is None
        a_hit, hitter = self._hit_fraction() if hit else (None, None)
        doomed = hitter if hit else (None if app.dead[app.focus] else self._doomed())
        self.slow = doomed is not None
        self._set_view(self._view_for(doomed) if self.slow else self.views[self.view_choice][1])
        n_sub = SUB * (SLOWMO if self.slow else 1)
        for k in range(1, n_sub + 1):
            a = k / n_sub
            if a_hit is not None and a > a_hit:
                break
            self._frame(a, 1 / FPS, 1, SUB / n_sub)
            self._show()
        if a_hit is not None:
            self._explode(a_hit)
            self.slow = False
            for _ in range(int(2.2 * FPS)):
                self._frame(a_hit, 1 / FPS, 1, 0.0)
                self._show()
        self.prev_sat = env.sat[:3].copy()

    def _history(self):
        return self.paths[self.app.focus]

    def _path_color(self):
        return self.app.policies[self.app.focus].color

    def _clock_text(self):
        w, t = self.app.world, self.app.world.t
        nxt = [c for c in w.next_conjunctions() if not (self.app.dead[c[1]] or self.app.dead[c[2]])]
        sub = "Orbits and Earth in step"
        if nxt:
            dt_, i, j = nxt[0]
            sub = (f"Next orbit crossing: {self.app.policies[i].name} and {self.app.policies[j].name} "
                   f"in {int(dt_) // 60}:{int(dt_) % 60:02d}")
        return f"T+{int(t) // 60:02d}:{int(t) % 60:02d}", sub

    # ---------------------------------------------------------------- orbit of the followed satellite
    def _orbit_at(self, t, warp):
        """Hill -> ECI rotation of the followed satellite's own orbit, and Earth's rotation angle, at time t."""
        return self.app.world.frame(self.app.focus, t), self.theta0 + OMEGA_E * t

    def _mouse(self):
        x, y = mouse_pos() if self.window else (-1, -1)
        return x - PANEL_W, y

    def _show(self):
        self.app.collect_explanations()
        shake = (0, 0)
        if self.explosion is not None:
            amp = 14 * max(0.0, 1 - self.explosion["t"] / 0.8)
            shake = tuple(self.rng.normal(0, amp, 2).astype(int))
        self.window.fill((0, 0, 0))
        self.window.blit(self.surf, (PANEL_W + shake[0], shake[1]))
        self.window.blit(self.panel, (0, 0))
        if self.recorder is not None:
            self.recorder.add(self.window)
        pygame.event.pump()
        present(self.window)
        self.clock.tick(FPS)

    # ---------------------------------------------------------------- teammates
    def _draw_others(self, alpha, sat, sun, sun_on, fill, dt):
        """Called before the objects are drawn: start this frame's name tags with the followed satellite."""
        pol = self.app.policies[self.app.focus]
        self.tags = [(sat, pol.name, pol.color, True)]
        self.booms.clear()

    def _draw_threat(self, th, pc, tc, tracked, dist):
        """A teammate crossing our orbit is drawn as the spacecraft it is, with its name."""
        w = self.app.world
        if not w.is_mate(th):
            return super()._draw_threat(th, pc, tc, tracked, dist)
        pol = self.app.policies[th.id - SAT_ID0]
        if pc[2] > 1.0:
            v = self.cam.pos + pc @ self.cam.R
            sun = self._sun()
            draw_polys(self.surf, mesh_polys(self.model.world(v, self._wing_angle(sun)), self.model.mesh, self.cam,
                                             sun, 1.0, fill=0.3))
            self.tags.append((v, pol.name, pol.color, False))
        else:
            self.markers.append((dist, pc, pol.color))

    def _small_boom(self, c):
        d = self.rng.normal(size=(200, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.particles.emit(c, d[:150] * self.rng.uniform(1, 10, (150, 1)), self.rng.uniform(0.8, 2.0, 150), 0.4, 2.4, FIRE, drag=1.4)
        self.particles.emit(c, d[150:] * self.rng.uniform(1, 3, (50, 1)), self.rng.uniform(2.0, 4.0, 50), 1.0, 4.0, SMOKE, drag=0.5)
        self.particles.emit(c, d[:80] * self.rng.uniform(15, 35, (80, 1)), self.rng.uniform(0.4, 1.0, 80), 0.05, 0.05, SPARK)

    def _draw_markers(self):
        super()._draw_markers()
        for v, name, col, focus in self.tags:
            pc = self.cam.to_cam(v)
            if pc[2] < 1.0:
                continue
            x, y = self.cam.project(pc)
            y -= self.cam.f * 2.6 / pc[2] + 6                     # just above the satellite on screen
            if not (0 < x < W and 0 < y < H):
                continue
            img = self.f_tag.render(name, True, col)
            r = img.get_rect(midbottom=(x, y)).inflate(12, 6)
            if focus:                                   # how the followed satellite is moving, under its name
                sat = self.env.sat
                away, speed = float(np.linalg.norm(sat[:3])), float(np.linalg.norm(sat[3:]))
                move = (f"{away:.0f} m from its slot, {speed:.1f} m/s" if away >= 1 or speed >= 0.05
                        else "on station")
                sub = self.f_tag.render(move, True, INK)
                r = pygame.Rect(0, 0, max(img.get_width(), sub.get_width()) + 14, img.get_height() + sub.get_height() + 8)
                r.midbottom = (x, y)
            pygame.draw.rect(self.surf, (8, 14, 26), r, border_radius=6)
            pygame.draw.rect(self.surf, col, r, 2 if focus else 1, border_radius=6)
            if focus:
                self.surf.blit(img, img.get_rect(midtop=(r.centerx, r.top + 3)))
                self.surf.blit(sub, sub.get_rect(midbottom=(r.centerx, r.bottom - 4)))
            else:
                self.surf.blit(img, img.get_rect(center=r.center))

    # ---------------------------------------------------------------- controls
    # ---------------------------------------------------------------- orbit map
    def _globe_view(self):
        """Orthographic view axes looking down at the followed satellite from outside, north up."""
        w, t = self.app.world, self.vis_t
        pf = w.frame(self.app.focus, t)[:, 0]
        wv = 0.8 * pf + np.array([0, 0, 0.35])
        wv /= np.linalg.norm(wv)
        up = np.array([0, 0, 1.0]) - wv[2] * wv
        up /= np.linalg.norm(up)
        return np.array([np.cross(up, wv), up, wv])

    def _draw_fleet_globe(self, globe, size, scale, ox, oy, cache, big):
        app, w, t = self.app, self.app.world, self.vis_t
        V = self._globe_view()
        theta = self.theta0 + OMEGA_E * t
        if cache.get("img") is None or self.frame - cache.get("frame", -99) >= 8:
            sun = w.frame(app.focus, t) @ self._sun()
            img = globe.render(_rz(-theta) @ V.T, V @ sun)
            cache["img"], cache["frame"] = pygame.image.frombuffer(img.tobytes(), (size, size), "RGB"), self.frame
        self.surf.blit(cache["img"], (ox, oy))
        ctr = np.array([ox + size / 2, oy + size / 2])

        def proj(P):
            Q = (P / R_EARTH) @ V.T
            xy = ctr + np.stack([Q[:, 0], -Q[:, 1]], 1) * scale
            hidden = (Q[:, 2] < 0) & (Q[:, 0] ** 2 + Q[:, 1] ** 2 < 1)
            return xy, hidden, Q[:, 2] >= 0

        u = self.deb_u0 + self.n * self.deb_a ** -1.5 * t
        cu, su = np.cos(u), np.sin(u)
        x, y, z = cu, su * np.cos(self.deb_inc), su * np.sin(self.deb_inc)
        cr, sr = np.cos(self.deb_raan), np.sin(self.deb_raan)
        P = R_EARTH * self.deb_a[:, None] * np.stack([cr * x - sr * y, sr * x + cr * y, z], 1)
        xy, hid, _ = proj(P)
        for (px, py), h in zip(xy, hid):
            if not h:
                self.surf.set_at((int(px), int(py)), (120, 96, 60))
        order = [j for j in range(w.n) if j != app.focus] + [app.focus]          # followed orbit on top
        for j in order:
            col = np.array(app.policies[j].color, float)
            oxy, ohid, ofront = proj(w.orbit_path(j, 240 if big else 140))
            focus = j == app.focus
            wid = (4 if big else 3) if focus else 2
            for k in range(1, len(oxy)):
                if ohid[k] or ohid[k - 1]:
                    continue
                if ofront[k]:                    # near side: full colour; far side: dimmer and dashed
                    if focus:
                        pygame.draw.line(self.surf, (8, 12, 22), oxy[k - 1], oxy[k], wid + 2)
                    pygame.draw.line(self.surf, col, oxy[k - 1], oxy[k], wid)
                elif k % 2:
                    pygame.draw.line(self.surf, col * 0.55, oxy[k - 1], oxy[k], 1)
        if big:                                  # where the next crossings will happen
            for dt_, i, j in w.next_conjunctions()[:6]:
                p = w.frame(i, t + dt_)[:, 0] * w.r
                xy, h, _ = proj(p[None])
                qx, qy = xy[0]
                if h[0]:
                    continue
                for col_, wd in (((8, 12, 22), 5), (INK, 2)):      # white X with a dark outline: neutral, never an agent colour
                    pygame.draw.line(self.surf, col_, (qx - 7, qy - 7), (qx + 7, qy + 7), wd)
                    pygame.draw.line(self.surf, col_, (qx - 7, qy + 7), (qx + 7, qy - 7), wd)
                if not MAP.collidepoint(qx, qy):
                    continue
                a, b_ = app.policies[i].name, app.policies[j].name
                label = f"{a} / {b_}  {int(dt_) // 60}:{int(dt_) % 60:02d}"
                lw = self.f_small.size(label)[0]
                lx = qx + 11 if qx + 11 + lw < MAP.right - 8 else qx - 11 - lw       # keep it inside the map
                self._text(label, (max(MAP.left + 8, lx), qy - 9), self.f_small, INK)
        for j in order:
            pol = app.policies[j]
            xy, h, _ = proj(w.world_pos(j)[None])
            px, py = xy[0]
            if h[0]:
                continue
            if app.dead[j]:
                pygame.draw.circle(self.surf, ROSE, (px, py), 5, 1)
                continue
            pygame.draw.circle(self.surf, pol.color, (px, py), 6 if j == app.focus else 4)
            if j == app.focus:
                pygame.draw.circle(self.surf, pol.color, (px, py), 9 + (self.frame % 32) * 0.4, 1)
            label = pol.name if big else str(j + 1)
            self._text(label, (px + 8, py - 8), self.f_small if big else self.f_tag, pol.color)

    def _draw_globe_now(self, sun_lvlh):
        self._panel(GLOBE, "Orbits", f"{self.app.world.n} satellites, {self.env.cfg['altitude_km']} km, live")
        self.globe_cache_small = getattr(self, "globe_cache_small", {})
        self._draw_fleet_globe(self.globe, self.g_size, self.g_scale, GLOBE.left + (GLOBE.width - self.g_size) // 2,
                               GLOBE.top + 50, self.globe_cache_small, False)

    def _draw_map(self):
        if self.big_globe is None:
            gs = 560
            self.big_scale = 236.0
            gx, gy = np.meshgrid((np.arange(gs) + 0.5 - gs / 2) / self.big_scale,
                                 -(np.arange(gs) + 0.5 - gs / 2) / self.big_scale)
            origins = np.stack([gx, gy, np.full_like(gx, 3.0)], -1)
            self.big_globe = EarthView(self.tex, origins, np.broadcast_to([0, 0, -1.0], origins.shape), (0, 0, 0),
                                       1.0, 0.03)
            self.big_size, self.big_cache = gs, {}
        self._panel(MAP, "Orbit map", "Every satellite flies its own orbit. Crosses mark where two orbits meet next.")
        self._draw_fleet_globe(self.big_globe, self.big_size, self.big_scale, MAP.left + (MAP.width - self.big_size) // 2,
                               MAP.top + 56, self.big_cache, True)
        app = self.app                                         # legend: one swatch per orbit, three columns
        y0 = MAP.top + 56 + self.big_size + 10
        for k, pol in enumerate(app.policies):
            x = MAP.left + 24 + (k % 3) * 186
            y = y0 + (k // 3) * 24
            pygame.draw.line(self.surf, pol.color, (x, y + 10), (x + 26, y + 10), 4 if k == app.focus else 2)
            self._text(pol.name, (x + 34, y), self.f_small, INK if k == app.focus else C["dim"])

    def _draw_hud(self, worst):
        if self.show_map:
            self._draw_map()
        super()._draw_hud(worst)
        app = self.app
        mouse = self._mouse()
        name = app.policies[app.focus].name
        items = [(LAUNCH_BUTTON, f"Launch at {name}", "M", ROSE),
                 (STORM_BUTTON, "Meteor storm", "B", AMBER),
                 (SHARE_BUTTON, f"Shared sensing: {'on' if app.world.shared_sensing else 'off'}", "S", C["sensor"]),
                 (PULSE_BUTTON, f"Wave every {app.world.pulse_every} s", "[ ]", C["sensor"])]
        for rect, text, key, col in items:
            hover = rect.collidepoint(mouse)
            pygame.draw.rect(self.surf, (22, 34, 58) if hover else (8, 14, 26), rect, border_radius=8)
            pygame.draw.rect(self.surf, col if hover else C["line"], rect, 1, border_radius=8)
            pygame.draw.circle(self.surf, col, (rect.left + 18, rect.centery), 5)
            font = self.f_body if self.f_body.size(text)[0] < rect.width - 64 else self.f_small
            self._text(text, (rect.left + 32, rect.top + (8 if font is self.f_body else 10)), font, C["text"])
            img = self.f_small.render(key, True, C["dim"])
            self.surf.blit(img, (rect.right - img.get_width() - 8, rect.top + 10))
        # satellite switcher
        pol = app.policies[app.focus]
        for rect, d in ((PREV_BUTTON, -1), (NEXT_BUTTON, 1)):
            hover = rect.collidepoint(mouse)
            pygame.draw.rect(self.surf, (22, 34, 58) if hover else (8, 14, 26), rect, border_radius=8)
            pygame.draw.rect(self.surf, pol.color if hover else C["line"], rect, 1, border_radius=8)
            cx, cy = rect.center
            pygame.draw.polygon(self.surf, C["text"], [(cx + 5 * d, cy), (cx - 4 * d, cy - 7), (cx - 4 * d, cy + 7)])
        mid = pygame.Rect(PREV_BUTTON.right + 4, PREV_BUTTON.top, NEXT_BUTTON.left - PREV_BUTTON.right - 8, 34)
        pygame.draw.rect(self.surf, (8, 14, 26), mid, border_radius=8)
        pygame.draw.rect(self.surf, pol.color, mid, 1, border_radius=8)
        font = self.f_body if self.f_body.size(pol.name)[0] < mid.width - 12 else self.f_small
        img = font.render(pol.name, True, pol.color)
        self.surf.blit(img, img.get_rect(center=mid.center))
        for k, p in enumerate(app.policies):
            r = CHIP(k)
            dead = app.dead[k]
            pygame.draw.rect(self.surf, p.color if k == app.focus else (8, 14, 26), r, border_radius=5)
            pygame.draw.rect(self.surf, p.color if not dead else ROSE, r, 1, border_radius=5)
            n = self.f_small.render(str(k + 1), True, (8, 14, 26) if k == app.focus else (p.color if not dead else ROSE))
            self.surf.blit(n, n.get_rect(center=r.center))
        r = ORBIT_BUTTON.move(0, 24)
        hover = r.collidepoint(mouse)
        pygame.draw.rect(self.surf, (22, 34, 58) if hover else (8, 14, 26), r, border_radius=8)
        pygame.draw.rect(self.surf, C["line"], r, 1, border_radius=8)
        pygame.draw.circle(self.surf, C["safety"], (r.left + 18, r.centery), 5, 0 if self.show_map else 1)
        self._text("Close orbit map" if self.show_map else "Open orbit map", (r.left + 32, r.top + 8), self.f_body,
                   C["text"])
        img = self.f_small.render("O", True, C["dim"])
        self.surf.blit(img, (r.right - img.get_width() - 8, r.top + 10))
        if app.paused:
            img = self.f_big.render("Paused", True, INK)
            self.surf.blit(img, img.get_rect(midtop=(W / 2, 110)))

    def handle_event(self, e):
        """Main-view buttons and clicks. Panel clicks are handled by the app."""
        if e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP) and hasattr(e, "pos"):
            if e.pos[0] < PANEL_W:
                return False
            local = pygame.event.Event(e.type, {**e.dict, "pos": (e.pos[0] - PANEL_W, e.pos[1])})
            if super().handle_event(local):
                return True
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                p = local.pos
                for rect, action in ((LAUNCH_BUTTON, "launch"), (STORM_BUTTON, "storm"), (SHARE_BUTTON, "share"),
                                     (PULSE_BUTTON, "pulse")):
                    if rect.collidepoint(p):
                        self.app.command(action)
                        return True
                n = self.app.world.n
                if PREV_BUTTON.collidepoint(p) or NEXT_BUTTON.collidepoint(p):
                    self.app.set_focus((self.app.focus + (1 if NEXT_BUTTON.collidepoint(p) else -1)) % n)
                    return True
                for k in range(n):
                    if CHIP(k).collidepoint(p):
                        self.app.set_focus(k)
                        return True
                if ORBIT_BUTTON.move(0, 24).collidepoint(p) or GLOBE.collidepoint(p) or \
                        (self.show_map and MAP.collidepoint(p)):
                    self.show_map = not self.show_map
                    return True
                if pygame.Rect(24, 160, 180, 300).collidepoint(p):
                    return True                                   # gaps between the buttons: not a throw
                if not (BUTTON.collidepoint(p) or VIEW_BUTTON.collidepoint(p)):
                    self.app.command("launch_from", self.click_direction(p))
                    return True
            return False
        return super().handle_event(e)

    def click_direction(self, p):
        """Unit vector (Hill frame) from the followed satellite toward what is under the mouse."""
        cam = self.cam
        d = np.array([(p[0] - cam.cx) / cam.f, -(p[1] - cam.cy) / cam.f, 1.0]) @ cam.R
        sat = self.env.sat[:3]
        target = cam.pos + d * 60.0                                   # a point in space along that ray
        u = target - sat
        return u / np.linalg.norm(u)

    # ---------------------------------------------------------------- the XAI panel
    def _draw_panel(self):
        s, app = self.panel, self.app
        s.fill(BG)
        pygame.draw.line(s, LINE, (PANEL_W - 1, 0), (PANEL_W - 1, H))
        y = 14
        s.blit(self.p_title.render("Fleet and explanations", True, INK), (16, y))
        y += 30
        s.blit(self.p_small.render(f"{app.world.n} satellites, one per RL technique. Click a row to follow it.",
                                   True, DIM), (16, y))
        y += 26
        fx = 236                                          # columns: fuel bar, dodged, hits
        for x, h in ((fx, "fuel"), (fx + 96, "dodged"), (fx + 160, "hits")):
            s.blit(self.p_small.render(h, True, DIM), (x, y))
        y += 22
        self.rows = []
        for i, pol in enumerate(app.policies):
            r = pygame.Rect(8, y, PANEL_W - 16, 38)
            self.rows.append(r)
            base, st = app.world.bases[i], app.world.stats[i]
            if i == app.focus:
                pygame.draw.rect(s, (22, 34, 58), r, border_radius=7)
                pygame.draw.rect(s, pol.color, r, 1, border_radius=7)
            pygame.draw.circle(s, pol.color, (r.left + 16, r.top + 12), 6)
            s.blit(self.p_body.render(pol.name, True, INK), (r.left + 30, r.top + 2))
            if app.dead[i]:
                status, col = f"destroyed, back in {app.dead[i]} s", ROSE
            elif i in app.world.roles:
                status, col = ("right of way: speeds up" if app.world.roles[i]["role"] == "speed up"
                               else "right of way: slows down"), C["sensor"]
            elif np.linalg.norm(base.last_dv) > 1e-6:
                status, col = f"burning {np.linalg.norm(base.last_dv):.2f} m/s", AMBER
            else:
                status, col = f"coasting, {len(base.tracks)} tracked", DIM
            s.blit(self.p_small.render(status, True, col), (r.left + 30, r.top + 20))
            frac = base.fuel / base.cfg["fuel_kg"]
            pygame.draw.rect(s, LINE, (fx, r.top + 13, 80, 12), 1, border_radius=3)
            pygame.draw.rect(s, GOOD if frac > 0.4 else AMBER if frac > 0.15 else ROSE,
                             (fx + 1, r.top + 14, int(78 * frac), 10), border_radius=2)
            s.blit(self.p_body.render(f"{st['dodges']}", True, GOOD), (fx + 96, r.top + 9))
            s.blit(self.p_body.render(f"{st['hits']}", True, ROSE if st["hits"] else DIM), (fx + 160, r.top + 9))
            y += 40
        y += 6
        pygame.draw.line(s, LINE, (12, y), (PANEL_W - 12, y))
        y = self._draw_card(y + 10)
        pygame.draw.line(s, LINE, (12, y), (PANEL_W - 12, y))
        self._draw_log(y + 8)

    def _facts(self, e):
        """The decision in three short labelled lines: the threat, what it needed, what the agent chose."""
        by = {r["label"]: r for r in e["rows"]}
        coast, me, cheap = by["coast"], by["agent's burn"], by.get("cheapest safe burn")
        u, out = e.get("urgency"), []
        if not math.isfinite(coast["miss"]):
            out.append(("Threat", "nothing tracked is heading for it", DIM))
        else:
            where = f"{u['dist'] / 1e3:.0f} km away, " if u else ""
            fate = "a hit if it coasts" if coast["hit"] else ("a safe pass" if coast["safe"] else "too close")
            when = "passing now" if coast["t"] < 1 else f"passes in {coast['t']:.0f} s"
            out.append(("Threat", f"{where}{when} at {coast['miss']:.1f} m: {fate}",
                        ROSE if coast["hit"] else GOOD if coast["safe"] else AMBER))
        if u:
            out.append(("Needed", f"about {u['need_now']:.2f} m/s now, only {u['need_20']:.2f} m/s with 20 s to spare",
                        INK))
        if me["dv"] > 1e-6:
            if coast["safe"]:
                txt = f"coasting was already safe; it bought extra margin for {me['g']:.0f} g"
            elif me["safe"] and cheap is not None:
                extra = me["g"] - cheap["g"]
                txt = (f"pass at {me['miss']:.0f} m; cheapest safe burn was {cheap['dv']:.2f} m/s"
                       + (f", so {extra:.0f} g went on margin" if extra > 0.5 else ", no fuel wasted"))
            elif me["safe"]:
                txt = f"pass at {me['miss']:.0f} m"
            else:
                txt = f"only reaches {me['miss']:.1f} m" + (f"; {cheap['dv']:.2f} m/s would be safe" if cheap else "")
            out.append(("Choice", txt, GOOD if me["safe"] else AMBER))
        else:
            out.append(("Choice", "coast and save fuel" if coast["safe"] or not math.isfinite(coast["miss"])
                        else "no burn yet: the gate or the policy waits a step", DIM if coast["safe"] else AMBER))
        role = e.get("role")
        if role:
            other = self.app.policies[role["other"]].name
            fast = role["role"] == "speed up"
            out.append(("Crossing", f"{'speeds up' if fast else 'slows down'} along its orbit while {other} "
                                    f"{'slows down' if fast else 'speeds up'}; they cross in {role['tca']:.0f} s",
                        C["sensor"]))
        return out

    def _draw_card(self, y):
        s, app = self.panel, self.app
        pol = app.policies[app.focus]
        card = app.cards[app.focus]
        s.blit(self.p_head.render(f"Why {pol.name} did that", True, pol.color), (16, y))
        if card is None:
            y += 28
            for line in wrap(self.p_small, f"{pol.name} ({pol.blurb}) has not met a threat yet. Throw one at it: "
                                           "press M or click in space.", PANEL_W - 32):
                s.blit(self.p_small.render(line, True, DIM), (16, y))
                y += 19
            return y + 160
        e, t = card
        stamp = self.p_small.render(f"T+{int(t) // 60:02d}:{int(t) % 60:02d}", True, DIM)
        s.blit(stamp, (PANEL_W - 16 - stamp.get_width(), y + 3))
        y += 28
        burned = e["dv"] > 1e-6
        me = next(r for r in e["rows"] if r["label"] == "agent's burn")
        head = (f"Burned {e['dv']:.2f} m/s ({me['g']:.0f} g of fuel), along {e['direction']}" if burned
                else "Coasted: no burn this second")
        chip = self.p_body.render(head, True, (10, 16, 28) if burned else INK)
        cr = pygame.Rect(14, y, min(chip.get_width() + 16, PANEL_W - 28), 26)
        pygame.draw.rect(s, AMBER if burned else (30, 44, 70), cr, border_radius=6)
        s.blit(chip, (cr.left + 8, cr.top + 3))
        y += 34
        for label, txt, col in self._facts(e):
            s.blit(self.p_small.render(label, True, DIM), (16, y))
            for line in wrap(self.p_small, txt, PANEL_W - 112)[:2]:
                s.blit(self.p_small.render(line, True, col), (96, y))
                y += 19
            y += 2
        y += 6
        cols = (16, 196, 262, 324)
        for x, h in zip(cols, ("What if it had...", "m/s", "fuel g", "closest pass")):
            s.blit(self.p_small.render(h, True, DIM), (x, y))
        y += 20
        for row in e["rows"][:4]:
            mine = row["label"] == "agent's burn"
            if mine:
                pygame.draw.rect(s, (22, 34, 58), (10, y - 1, PANEL_W - 20, 20), border_radius=4)
            col = ROSE if row["hit"] else GOOD if row["safe"] else AMBER
            s.blit(self.p_small.render(row["label"], True, INK if mine else DIM), (cols[0], y))
            s.blit(self.p_small.render(f"{row['dv']:.2f}", True, INK), (cols[1], y))
            s.blit(self.p_small.render(f"{row['g']:.0f}", True, INK), (cols[2], y))
            miss = "nothing near" if not math.isfinite(row["miss"]) else (
                f"{row['miss']:.1f} m " + ("hit" if row["hit"] else "safe" if row["safe"] else "close"))
            s.blit(self.p_small.render(miss, True, col), (cols[3], y))
            y += 20
        if e.get("shap") and y < H - 260:
            y += 8
            s.blit(self.p_small.render(f"What decided the burn size (SHAP, sums to {e['shap_value']:.2f} m/s)", True, DIM),
                   (16, y))
            y += 21
            top = [g for g in e["shap"] if abs(g[1]) > 1e-4][:3] or e["shap"][:1]
            scale = max(1e-6, max(abs(p) for _, p in top))
            for g, p in top:
                g = g.replace("object in slot ", "tracked object ")
                s.blit(self.p_small.render(g, True, INK), (16, y))
                x0, wmax = 250, 110
                wpx = max(2, int(wmax * abs(p) / scale))
                rect = pygame.Rect(x0, y + 4, wpx, 11) if p >= 0 else pygame.Rect(x0 - wpx, y + 4, wpx, 11)
                pygame.draw.rect(s, AMBER if p >= 0 else C["sensor"], rect, border_radius=2)
                pygame.draw.line(s, LINE, (x0, y), (x0, y + 18))
                val = self.p_small.render(f"{p:+.2f}", True, DIM)
                s.blit(val, (PANEL_W - 16 - val.get_width(), y))
                y += 20
        rule = e.get("rule")
        if rule and y < H - 200:
            y += 8
            label = "Burn gate rule" if rule.get("gate") else f"Rule it follows (decision tree, R\u00b2 {rule['fidelity']:.2f})"
            s.blit(self.p_small.render(label, True, DIM), (16, y))
            y += 20
            for line in wrap(self.p_small, rule["text"], PANEL_W - 32)[:2]:
                s.blit(self.p_small.render(line, True, app.policies[app.focus].color), (16, y))
                y += 19
        return y + 8

    def _draw_log(self, y):
        s, app = self.panel, self.app
        s.blit(self.p_head.render("Mission log", True, INK), (16, y))
        y += 28
        for entry in list(app.log)[::-1]:
            if y > H - 22:
                break
            col = entry.get("color", DIM)
            pygame.draw.circle(s, col, (21, y + 9), 5)
            for line in wrap(self.p_small, entry["text"], PANEL_W - 50)[:3]:
                if y > H - 20:
                    break
                s.blit(self.p_small.render(line, True, entry.get("ink", INK)), (34, y))
                y += 18
            y += 5

    def panel_click(self, pos):
        for i, r in enumerate(getattr(self, "rows", [])):
            if r.collidepoint(pos):
                return i
        return None
