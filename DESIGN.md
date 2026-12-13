# ORBIT-RL design

This file is the single source of truth for how the program (`app.py`, `render/`) and its companions
(the deck `docs/make_presentation.py` and the plots in `agents/evaluate.py`) look.

## Scene

The program is an operations console that floats beside a real Earth. It is used in a lit room on a
laptop or projector, so the surface is a deep night-side navy and the data is bright. The Earth and
the satellite are the imagery; the interface stays flat and quiet around them.

## Colour

| Token | RGB | Use |
|---|---|---|
| `BG` | 7, 11, 21 | panel background |
| `LINE` | 44, 58, 84 | dividers, empty gauges |
| `INK` | 226, 232, 244 | primary text, neutral marks (orbit crossings) |
| `DIM` | 140, 152, 178 | labels, secondary text |
| `AMBER` | 232, 163, 61 | burns, fuel spent, warnings |
| `ROSE` | 240, 92, 110 | collisions, hits, destroyed |
| `GOOD` | 120, 208, 138 | safe passes, dodges, full tank |
| `C["sensor"]` | 95, 211, 230 | radar pulse, shared sensing, right of way |

Each colour keeps one meaning everywhere: amber means fuel and action, rose means danger, green
means safe, cyan means sensing and coordination.

**Agent colours** (`agents/runtime.INFO`, copied in the deck) identify a satellite everywhere: its
row, tag, orbit ring, log dot, chart bar and curve. Hues are spread so neighbours never look alike
on the dark Earth.

Q-learning 255,209,102 · SARSA 255,128,92 · DQN 240,98,160 · A2C 178,140,255 · PPO 84,164,255 ·
Recurrent PPO 45,212,205 · SAC 112,220,120 · MAPPO 200,236,92 · Rule-based 176,190,197

## Type

Bahnschrift, a DIN-style engineering face that ships with Windows. Falls back to the pygame
default font.

| Role | Size | Where |
|---|---|---|
| Panel title | 22 | "Fleet and explanations" |
| Section head | 19 | "Why PPO did that", "Mission log" |
| Body / names | 17 | agent names, buttons, burn chip |
| Small | 15 | status lines, table cells, log entries |
| HUD big / huge | 36 / 56 | clock, banners |

Text is sentence case. There are no all-caps labels.

## Layout

* The window is 1740 × 880: a 460 px fleet panel on the left and a 1280 × 880 3-D view.
* The panel, from top to bottom:
  * fleet rows, 40 px each: colour dot, name and status, fuel gauge, dodged count, hit count;
  * the "Why ... did that" card: burn chip, then labelled facts (Threat, Needed, Choice, Crossing),
    the what-if table, SHAP bars and the learned rule;
  * the mission log, which takes the remaining height.
* The 3-D view: buttons in a 206 px column on the left; radar at bottom left; telemetry bar at the
  bottom; orbit globe at top right; collision banner at top centre. The orbit map (O) opens below
  the banner, with a legend under the globe.
* Orbit rings:
  * the near side is drawn in full colour (2 px, the followed satellite 3–4 px with a dark
    outline);
  * the far side is dashed at 55% brightness;
  * crossings are a white X with a dark outline, labelled with both names and the countdown.

## Performance budget

The program targets 32 fps with all agents flying. Full-screen layers are composited only where
something was drawn (`get_bounding_rect`, pulse dirty rect). The Earth is ray-shaded at
582 × 400 on worker threads and upscaled.
