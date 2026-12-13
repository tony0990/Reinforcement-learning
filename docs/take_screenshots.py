"""Screenshots of the program for the presentation -> docs/img/ (headless, about a minute).

    python docs/take_screenshots.py
"""
import os
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pygame                                   # noqa: E402

from agents.runtime import available            # noqa: E402
from app import FleetApp                        # noqa: E402
from render.fleet_view import MAP, PANEL_W      # noqa: E402
from render.renderer import RADAR               # noqa: E402

OUT = ROOT / "docs/img"
OUT.mkdir(parents=True, exist_ok=True)


class _NoWait:
    def tick(self, *a):
        return 0


def run(app, ticks):
    for _ in range(ticks):
        app.step()
        app.renderer.tick()
    app.collect_explanations(wait=True)
    app.renderer.tick()


def save(app, name, crop=None):
    surf = app.renderer.window
    if crop:
        surf = surf.subsurface(pygame.Rect(crop))
    pygame.image.save(surf, str(OUT / name))
    print("saved", name)


def main():
    app = FleetApp(available(), seed=4)
    r = app.renderer
    r.clock = _NoWait()
    views = [v[0] for v in r.views]
    if "ppo" in available():
        app.set_focus(available().index("ppo"))
    run(app, 140)
    h = r.window.get_height()
    save(app, "chase.png")
    save(app, "hero.png", (PANEL_W + 330, 0, 620, h - 110))
    save(app, "hero_wide.png", (PANEL_W + 280, 60, 1000, 480))
    save(app, "xai_panel.png", (0, 0, PANEL_W, r.window.get_height()))
    save(app, "radar.png", RADAR.move(PANEL_W, 0).inflate(16, 16))
    r.view_choice = views.index("Side")
    run(app, 3)
    save(app, "side.png", (PANEL_W + 280, 0, 1000, h - 110))
    r.view_choice = views.index("Chase")
    app.world.barrage(14)
    run(app, 5)
    save(app, "storm.png", (PANEL_W + 280, 0, 700, h - 110))
    r.show_map = True
    run(app, 2)
    save(app, "orbit_map.png", MAP.move(PANEL_W, 0))


if __name__ == "__main__":
    main()
