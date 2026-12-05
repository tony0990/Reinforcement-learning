"""Textured Earth by per-pixel ray casting (numpy).

Ray-sphere hits are computed once for a fixed camera orientation; each frame only rotates the hit
normals into the Earth-fixed frame and samples the textures. Every pixel also gets a fixed texture
level picked from its ground footprint: 8k texels under the satellite, softer levels toward the
horizon so distant ground doesn't shimmer.

Textures: Solar System Scope (solarsystemscope.com/textures), CC BY 4.0, based on NASA imagery.
"""
from pathlib import Path

import numpy as np
import pygame

ASSETS = Path(__file__).resolve().parent / "assets"
ATMOS = np.array([0.30, 0.56, 1.0], np.float32)
SPACE = np.array([0.004, 0.008, 0.02], np.float32)
GLINT = np.array([1.0, 0.93, 0.8], np.float32)
TWILIGHT = np.array([1.0, 0.45, 0.2], np.float32)
LEVELS = (8192, 2048, 1024)   # texture widths, finest first


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _pack(*arrays):
    """Stack uint8 channels to 4 bytes per texel, viewed as one uint32 so a lookup is one gather."""
    return np.ascontiguousarray(np.concatenate(arrays, -1)).view(np.uint32).ravel()


def _asset(kind):
    hi = ASSETS / f"8k_earth_{kind}.jpg"
    return hi if hi.exists() else ASSETS / f"2k_earth_{kind}.jpg"


class EarthTextures:
    def __init__(self):
        surfs = {k: pygame.image.load(str(_asset(k))) for k in ("daymap", "nightmap", "clouds")}
        self.levels = []   # (W, H, day+cloud table, night+ocean table), finest first
        for width in LEVELS:
            size = (width, width // 2)
            arr = {k: np.ascontiguousarray(pygame.surfarray.array3d(
                s if s.get_size() == size else pygame.transform.smoothscale(s, size)).transpose(1, 0, 2))
                for k, s in surfs.items()}
            day = arr["daymap"]
            ocean = ((day[..., 2:3].astype(np.int16) > day[..., 0:1].astype(np.int16) + 10) * 255).astype(np.uint8)
            self.levels.append((width, width // 2, _pack(day, arr["clouds"][..., :1]), _pack(arr["nightmap"], ocean)))
            del arr, day, ocean

    def shade(self, n_ecef, lod_groups, cos_sun, haze, half_cos):
        """Colour (3, M) in 0..1 for unit normals in the Earth-fixed frame."""
        lon = np.arctan2(n_ecef[:, 1], n_ecef[:, 0]) + np.float32(np.pi)
        colat = np.float32(np.pi / 2) - np.arcsin(np.clip(n_ecef[:, 2], -1, 1))
        M = len(lon)
        a, b, sh = np.empty(M, np.uint32), np.empty(M, np.uint32), np.empty(M, np.uint32)
        for (W, H, ta, tb), sel in zip(self.levels, lod_groups):
            if not len(sel):
                continue
            fu, fv = np.float32(W / (2 * np.pi)), np.float32(H / np.pi)
            u = (lon[sel] * fu).astype(np.int32) % W
            v = np.minimum((colat[sel] * fv).astype(np.int32), H - 1)
            a[sel], b[sel] = ta[v * W + u], tb[v * W + u]
            # cloud shadow: the cloud a few texels away darkens this ground point
            off = max(1, W // 1400)
            sh[sel] = ta[np.minimum(v + off, H - 1) * W + (u + off) % W]
        unpack = lambda x: np.ascontiguousarray(x.view(np.uint8).reshape(-1, 4).T, dtype=np.float32) * np.float32(1 / 255)
        a, b = unpack(a), unpack(b)
        shadow = sh.view(np.uint8).reshape(-1, 4)[:, 3].astype(np.float32) * np.float32(0.5 / 255)
        col, cl = a[:3], a[3] * np.float32(0.95)
        night, ocean = b[:3], b[3]

        light = np.clip(cos_sun, 0, 1)
        dayf = smoothstep(-0.12, 0.2, cos_sun)
        clear = 1 - cl
        # gentle grade toward what orbital photos show: a little less saturated, brighter mid-tones
        lum = 0.3 * col[0] + 0.59 * col[1] + 0.11 * col[2]
        col *= np.float32(0.82)
        col += np.float32(0.18) * lum
        col *= (0.02 + 1.3 * np.sqrt(light) * (1 - shadow)) * clear
        col += cl * (0.012 + 1.1 * light)
        g = np.clip(half_cos, 0, 1)
        for _ in range(6):                                   # g ** 64, cheaply
            g *= g
        g *= ocean * clear * dayf * 0.9
        col += GLINT[:, None] * g
        night *= (1 - dayf) * (1 - 0.85 * cl) * 1.9          # city lights
        col += night
        tw = np.exp(-((cos_sun - 0.02) / 0.06) ** 2) * 0.22  # warm band along the terminator
        col += TWILIGHT[:, None] * (tw * clear)
        h = 0.07 + 0.65 * haze                               # air between us and the ground
        col *= 1 - h
        col += ATMOS[:, None] * (h * (0.03 + 0.9 * dayf))
        return col


class EarthView:
    """Earth (plus atmosphere glow) as seen by one set of rays, in a 'world' frame of your choice."""

    def __init__(self, tex, origins, dirs, center, radius, glow_scale):
        self.tex = tex
        self.h, self.w = dirs.shape[:2]
        d = dirs.reshape(-1, 3)
        o = np.broadcast_to(origins, dirs.shape).reshape(-1, 3)
        oc = o - np.asarray(center, float)
        b = np.einsum("ij,ij->i", oc, d)
        c = np.einsum("ij,ij->i", oc, oc) - radius ** 2
        disc = b * b - c
        root = np.sqrt(np.maximum(disc, 0))
        self.hit = (disc > 0) & (-b - root > 0)
        t = -b[self.hit] - root[self.hit]
        n = (oc[self.hit] + d[self.hit] * t[:, None]) / radius
        self.n = n.astype(np.float32)
        self.d = d[self.hit].astype(np.float32)
        self.haze = (np.clip(1 + np.einsum("ij,ij->i", n, d[self.hit]), 0, 1) ** 3).astype(np.float32)

        # texture level from each pixel's ground footprint (angle on the sphere to its neighbours)
        grid = np.full((self.h * self.w, 3), np.nan)
        grid[self.hit] = n
        grid = grid.reshape(self.h, self.w, 3)
        fpx = np.full((self.h, self.w), np.nan)
        fpy = np.full((self.h, self.w), np.nan)
        fpx[:, :-1] = np.arccos(np.clip(np.einsum("ijk,ijk->ij", grid[:, 1:], grid[:, :-1]), -1, 1))
        fpy[:-1] = np.arccos(np.clip(np.einsum("ijk,ijk->ij", grid[1:], grid[:-1]), -1, 1))
        fp = np.nan_to_num(np.fmax(fpx, fpy), nan=np.inf).reshape(-1)[self.hit]
        texel = [2 * np.pi / w for w in LEVELS]
        lod = np.where(fp < 2.5 * texel[0], 0, np.where(fp < 2.5 * texel[1], 1, 2))
        self.lod_groups = [np.flatnonzero(lod == k) for k in range(len(LEVELS))]

        miss = ~self.hit & (b < 0)
        closest = oc[miss] + d[miss] * (-b[miss])[:, None]
        dist = np.linalg.norm(closest, axis=1)
        glow = np.exp(-(dist / radius - 1) / glow_scale)
        keep = glow > 0.004
        self.glow_idx = np.flatnonzero(miss)[keep]
        self.glow_n = closest[keep] / dist[keep, None]
        self.glow_i = glow[keep].astype(np.float32)
        self.mask = self.hit.reshape(self.h, self.w)

    def render(self, world_to_ecef, sun_world):
        """Returns an (h, w, 3) uint8 image."""
        out = np.empty((self.h * self.w, 3), np.float32)
        out[:] = SPACE
        sun = np.asarray(sun_world, np.float32)
        if len(self.n):
            half = sun - self.d
            half_cos = np.einsum("ij,ij->i", self.n, half) / np.linalg.norm(half, axis=1)
            out[self.hit] = self.tex.shade(self.n @ world_to_ecef.T.astype(np.float32), self.lod_groups,
                                           self.n @ sun, self.haze, half_cos).T
        lit = self.glow_n @ sun_world
        out[self.glow_idx] += (self.glow_i * (0.06 + 0.94 * smoothstep(-0.35, 0.25, lit)))[:, None] * ATMOS
        out[self.glow_idx] += (self.glow_i * np.exp(-((lit + 0.12) / 0.15) ** 2) * 0.5)[:, None] * TWILIGHT
        out *= 255
        np.clip(out, 0, 255, out=out)
        return out.astype(np.uint8).reshape(self.h, self.w, 3)
