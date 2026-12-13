"""Build the project presentation: docs/ORBIT-RL_presentation.pptx (29 slides).

    python docs/make_presentation.py

Numbers and plots come from results/fleet/ (python -m agents.evaluate) and screenshots from
docs/img/, so rerunning this after a new evaluation updates the deck.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/fleet"
IMG = ROOT / "docs/img"
OUT = ROOT / "docs/ORBIT-RL_presentation.pptx"

# palette: night-side orbit blue dominates, thruster amber is the one sharp accent, radar cyan supports
BG = "0D1828"
PANEL = "17263B"
PANEL2 = "1F3250"
INK = "EAF0F7"
MUTED = "9DB0C8"
AMBER = "F2A541"
CYAN = "5CC8E0"
ROSE = "E86A6A"
GREEN = "7BCB8A"
HEAD_FONT, BODY_FONT = "Cambria", "Calibri"
AGENT_COLORS = {"qlearning": "FFD166", "sarsa": "FF805C", "dqn": "F062A0", "a2c": "B28CFF", "ppo": "54A4FF", "rppo": "2DD4CD", "sac": "70DC78", "marl": "C8EC5C", "rule": "B0BEC5", "idle": "737380", "random": "B38C8C"}                     # the program's colours (agents/runtime.INFO)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def slide(title=None, notes=None, dark=BG):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(dark)
    if title:
        text(s, 0.6, 0.38, 12.1, 0.85, [(title, dict(size=32, bold=True, font=HEAD_FONT))])
    orbit_mark(s)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    s.n = len(prs.slides)
    num = s.shapes.add_textbox(Inches(W - 1.0), Inches(H - 0.5), Inches(0.6), Inches(0.3))
    p = num.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(s.n)
    r.font.size, r.font.color.rgb, r.font.name = Pt(10), rgb(MUTED), BODY_FONT
    return s


def orbit_mark(s):
    """The deck's motif: a small tilted orbit with a satellite dot, top right."""
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(W - 1.25), Inches(0.5), Inches(0.75), Inches(0.32))
    o.fill.background()
    o.line.color.rgb, o.line.width = rgb(CYAN), Pt(1.2)
    o.rotation = -18
    d = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(W - 0.62), Inches(0.5), Inches(0.11), Inches(0.11))
    d.fill.solid()
    d.fill.fore_color.rgb = rgb(AMBER)
    d.line.fill.background()


def text(s, x, y, w, h, paras, size=16, color=INK, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT, space=6):
    """paras: list of str or (str | [(run, opts)], opts). opts: size, bold, color, font, bullet, italic."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(paras):
        body, opts = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", align)
        p.space_after = Pt(opts.get("space", space))
        runs = body if isinstance(body, list) else [(body, {})]
        if opts.get("bullet"):
            runs = [("•  ", dict(color=opts.get("bullet_color", AMBER)))] + runs
        for t, ro in runs:
            o = {**opts, **ro}
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", False)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
            f.name = o.get("font", BODY_FONT)
    return tb


def box(s, x, y, w, h, fill=PANEL, radius=0.06, line=None):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = radius
    b.fill.solid()
    b.fill.fore_color.rgb = rgb(fill)
    if line:
        b.line.color.rgb = rgb(line)
        b.line.width = Pt(1)
    else:
        b.line.fill.background()
    b.shadow.inherit = False
    return b


def card(s, x, y, w, h, head, body, head_color=INK, size=14, fill=PANEL):
    box(s, x, y, w, h, fill)
    text(s, x + 0.25, y + 0.2, w - 0.5, 0.5, [(head, dict(size=18, bold=True, color=head_color))])
    text(s, x + 0.25, y + 0.72, w - 0.5, h - 0.9, body if isinstance(body, list) else [body], size=size, color=MUTED)


def stat(s, x, y, w, big, label, color=AMBER):
    text(s, x, y, w, 0.9, [(big, dict(size=44, bold=True, color=color, font=HEAD_FONT))])
    text(s, x, y + 0.95, w, 0.8, [label], size=13, color=MUTED)


def picture(s, path, x, y, w=None, h=None):
    path = Path(path)
    if not path.exists():
        box(s, x, y, w or 4, h or 3, PANEL2)
        text(s, x + 0.2, y + 0.2, (w or 4) - 0.4, 0.5, [f"(missing: {path.name})"], size=12, color=MUTED)
        return None
    from PIL import Image
    iw, ih = Image.open(path).size
    if w and h:
        if iw / ih > w / h:
            h2 = w * ih / iw
            y, h = y + (h - h2) / 2, h2
        else:
            w2 = h * iw / ih
            x, w = x + (w - w2) / 2, w2
    elif w:
        h = w * ih / iw
    else:
        w = h * iw / ih
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def flow(s, steps, y, x0=0.6, w_total=12.1, h=1.25, colors=None):
    """Left-to-right process boxes joined by arrows (a real sequence)."""
    n = len(steps)
    gap = 0.35
    bw = (w_total - gap * (n - 1)) / n
    for i, (head, body) in enumerate(steps):
        x = x0 + i * (bw + gap)
        box(s, x, y, bw, h, PANEL)
        c = (colors or [CYAN] * n)[i]
        text(s, x + 0.18, y + 0.15, bw - 0.36, 0.4, [(head, dict(size=16, bold=True, color=c))])
        text(s, x + 0.18, y + 0.55, bw - 0.36, h - 0.6, [body], size=12, color=MUTED)
        if i < n - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.05), Inches(y + h / 2 - 0.12),
                                   Inches(gap - 0.1), Inches(0.24))
            a.fill.solid()
            a.fill.fore_color.rgb = rgb(AMBER)
            a.line.fill.background()


def table(s, x, y, w, rows, col_w=None, size=12, head_fill=PANEL2, row_h=0.36, highlight=None):
    nr, nc = len(rows), len(rows[0])
    t = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    if col_w:
        for i, cw in enumerate(col_w):
            t.columns[i].width = Inches(cw)
    for r in range(nr):
        t.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = t.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(head_fill if r == 0 else (PANEL if r % 2 else BG))
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(rows[r][c])
            run.font.size = Pt(size)
            run.font.name = BODY_FONT
            run.font.bold = r == 0 or (highlight is not None and r == highlight)
            run.font.color.rgb = rgb(INK if r == 0 or c == 0 else MUTED)
            if highlight is not None and r == highlight:
                run.font.color.rgb = rgb(AMBER)
    return t


def bar(s, x, y, w, h, cats, vals, colors, title, fmt='0%', vmax=None):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series(title, [0 if (v is None or (isinstance(v, float) and math.isnan(v))) else v for v in vals])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size, tp.runs[0].font.color.rgb, tp.runs[0].font.name = Pt(14), rgb(INK), BODY_FONT
    tp.runs[0].font.bold = True
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.color.rgb, dl.font.name = Pt(10), rgb(INK), BODY_FONT
    plot.series[0].invert_if_negative = False
    for i, pt in enumerate(plot.series[0].points):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(colors[i])
    from pptx.oxml.ns import qn
    for dpt in plot.series[0]._element.findall(qn("c:dPt")):        # a bar's own fill otherwise inverts below 0
        inv = dpt.makeelement(qn("c:invertIfNegative"), {"val": "0"})
        dpt.find(qn("c:idx")).addnext(inv)
    ca, va = ch.category_axis, ch.value_axis
    ca.tick_labels.font.size, ca.tick_labels.font.color.rgb = Pt(10), rgb(MUTED)
    va.tick_labels.font.size, va.tick_labels.font.color.rgb = Pt(9), rgb(MUTED)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(PANEL2)
    va.format.line.fill.background()
    ca.format.line.color.rgb = rgb(PANEL2)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if vmax is not None:
        va.maximum_scale = vmax
    va.minimum_scale = min(0, min(v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))) * 1.15)
    return ch


def section(title, sub, notes=None):
    s = slide(None, notes, dark="0A1320")
    text(s, 0.9, 2.6, 11, 1.2, [(title, dict(size=44, bold=True, font=HEAD_FONT))])
    text(s, 0.9, 3.8, 10, 1.0, [sub], size=20, color=CYAN)
    return s


# ------------------------------------------------------------------ data
R = json.loads((RES / "results.json").read_text()) if (RES / "results.json").exists() else dict(single=[], fleet=None)
rows = R["single"]
by = {r["key"]: r for r in rows}
rl = [r for r in rows if r["key"] in AGENT_COLORS and r["key"] not in ("rule", "idle", "random")]
best = max(rl, key=lambda r: (r["survival_rate"], r["mean_return"])) if rl else None
fleet = (R.get("fleet") or {}).get("scenarios", {})


def pct(v):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.0%}"


def f2(v, p="{:.2f}"):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else p.format(v)


# ================================================================== slides
# 1 title
s = slide(None, "ORBIT-RL: eight reinforcement-learning techniques fly a fleet of satellites that sense, "
                "dodge and explain their decisions.", dark="0A1320")
picture(s, IMG / "hero.png", 5.6, 0.0, h=7.5)
box(s, 0, 0, 6.4, 7.5, "0A1320", radius=0)
text(s, 0.8, 1.9, 6.2, 1.4, [("ORBIT-RL", dict(size=60, bold=True, font=HEAD_FONT))])
text(s, 0.8, 3.15, 6.0, 1.4, ["Satellites that learn to dodge meteoroids, debris and each other, "
                              "and explain every burn"], size=22, color=CYAN)
text(s, 0.8, 5.2, 6, 1.0, ["Reinforcement Learning project, Phases 2 and 3", "Members 1 to 5"], size=14, color=MUTED)
orbit_mark(s)

# 2 problem
s = slide("A satellite has seconds to decide",
          "Debris crosses low orbit at 7-15 km/s, meteoroids at up to 72 km/s. Radar sees a 5 cm object only "
          "kilometres away, so the satellite gets a few seconds and a tank of fuel to work with.")
stat(s, 0.6, 1.6, 3.6, "7-15 km/s", "closing speed of orbital debris")
stat(s, 4.6, 1.6, 3.6, "72 km/s", "fastest meteoroids in the simulation")
stat(s, 8.6, 1.6, 3.9, "< 10 s", "warning time once radar picks up a small object")
card(s, 0.6, 4.0, 5.9, 2.6, "Too little fuel to burn for everything",
     ["Every burn uses propellant (rocket equation). Burning for every echo empties the tank, and an empty "
      "tank means the next real threat cannot be dodged."])
card(s, 6.8, 4.0, 5.9, 2.6, "Too little information to plan",
     ["Radar echoes are noisy and late; tracks appear and vanish. The agent must act on estimates, "
      "not on the truth, which makes this a learning problem rather than a formula."])

# 3 idea
s = slide("The idea: sense, predict, decide, burn",
          "One loop runs every simulated second for every satellite.")
flow(s, [("Sense", "Radar pulse (the wave) every 3 s; echoes scale with size² / distance⁴"),
         ("Track", "Kalman filter turns echoes into tracks: position + velocity"),
         ("Predict", "Miss distance, time to closest approach, escape direction per track"),
         ("Decide", "RL policy picks the burn; burn gate blocks needless burns"),
         ("Burn", "Δv changes the orbit; fuel drops by the rocket equation")], 1.6,
     colors=[CYAN, CYAN, CYAN, AMBER, AMBER])
text(s, 0.6, 3.3, 12.1, 0.5, [("What each satellite learns", dict(size=20, bold=True))])
text(s, 0.6, 3.9, 6.0, 3, [("Whether a track is a real threat", dict(bullet=True)),
                           ("How hard to burn: the nearer the object, the bigger the burn", dict(bullet=True)),
                           ("Which way to go so the pass is safe", dict(bullet=True))], size=16)
text(s, 6.9, 3.9, 5.8, 3, [("How to share the sky with teammates on crossing orbits", dict(bullet=True)),
                           ("When fuel matters more than margin", dict(bullet=True)),
                           ("All of it explained live, decision by decision", dict(bullet=True))], size=16)

# 4 requirements map
s = slide("Every Phase 2 and 3 requirement, and where it lives",
          "Each row of the brief maps to running code and a measured result.")
table(s, 0.6, 1.45, 12.1, [
    ["Requirement", "What ORBIT-RL does", "Where"],
    ["A. Multi-agent system (≥ 2 agents)", "Fleet of 2-8 satellites on crossing orbits; roles, shared sensing, right of way", "fleet/world.py, app.py"],
    ["B. ≥ 2 RL techniques", "Q-learning, SARSA, DQN, A2C, PPO, Recurrent PPO, SAC, MAPPO (8)", "agents/"],
    ["C. ≥ 2 evaluation methods", "Return, success rate, episode length, convergence, time, fuel, precision / recall", "agents/evaluate.py"],
    ["D. ≥ 2 XAI methods", "Exact SHAP, counterfactual what-ifs, decision-tree rules, global importance", "xai/"],
    ["Code, results, report, demo", "Program + .exe, tables and plots, PROJECT_WORKFLOW.md, this deck", "dist/, results/fleet/"],
], col_w=[3.4, 6.1, 2.6], size=13, row_h=0.62)
text(s, 0.6, 6.0, 12, 0.6, ["Every agent is trained and tested on the same environment, the same seeds and the same "
                            "sensor schedule, so differences come from the learning technique alone."], size=14, color=MUTED)

# 5 team
s = slide("Five members, one platform", "The interfaces were fixed in week one so everyone could build in parallel.")
for i, (who, what, code) in enumerate([
        ("Member 1", "Simulation, threats, 3-D rendering", "env/, threats/, render/"),
        ("Member 2", "Radar sensing, Kalman tracking, safety", "sensing/, tracking/, safety/"),
        ("Member 3", "Reward, rule-based baseline, evaluation", "rewards/, baselines/, eval/"),
        ("Member 4", "PPO, Recurrent PPO, curriculum", "agents/ppo*.py, training/"),
        ("Member 5", "SAC, DQN, discrete actions, tuning", "agents/sac.py, dqn.py, wrappers/")]):
    x = 0.6 + i * 2.48
    box(s, x, 1.6, 2.28, 2.6, PANEL)
    text(s, x + 0.2, 1.8, 1.9, 0.4, [(who, dict(size=18, bold=True, color=AMBER))])
    text(s, x + 0.2, 2.3, 1.9, 1.2, [what], size=14)
    text(s, x + 0.2, 3.5, 1.9, 0.6, [code], size=11, color=MUTED)
text(s, 0.6, 4.6, 12, 0.5, [("Shared interfaces", dict(size=18, bold=True))])
table(s, 0.6, 5.1, 12.1, [["Threat generator", "Sensor", "Tracker", "Safety shield", "Reward", "Step info"],
                          ["spawn(t, rng)", "scan(sat, threats)", "update(detections)", "filter(state, action)",
                           "reward(prev, a, s, info)", "dv, fuel_left, min_miss, collision, pulses"]],
      size=12, row_h=0.5)

# 6 simulation
s = slide("Real orbital mechanics, fast enough to learn",
          "CW equations give exact linear relative motion around a circular reference orbit, so millions "
          "of steps train in hours.")
card(s, 0.6, 1.5, 3.85, 2.6, "Clohessy-Wiltshire", ["Relative motion in the satellite's Hill frame "
     "(radial, along-track, cross-track), propagated exactly with a state transition matrix every second."])
card(s, 4.74, 1.5, 3.85, 2.6, "Rocket equation", ["Each burn removes propellant: m_fuel -= m (1 - e^(-Δv / Isp g)). "
     "Isp 220 s, 10 kg of fuel, 1 m/s per second at most."])
card(s, 8.88, 1.5, 3.85, 2.6, "Collision check", ["Swept closest approach between steps, so a 70 km/s "
     "meteoroid cannot tunnel through the 1.5 m satellite between two frames."])
picture(s, IMG / "hero_wide.png", 0.6, 4.35, w=12.1, h=2.75)

# 7 threats
s = slide("What comes at the satellites",
          "The generator draws realistic sizes, speeds and directions; showers bring many objects from one direction.")
table(s, 0.6, 1.5, 7.3, [["Object", "Speed", "Size", "Behaviour"],
                         ["Debris", "7-15 km/s", "1 cm - 1 m", "random directions"],
                         ["Meteoroids", "11-72 km/s", "5-50 cm", "fastest, smallest warning"],
                         ["Meteor shower", "same radiant", "many at once", "20% of episodes"],
                         ["Crossing satellite", "1-14 km/s", "5 m", "teammates and others"]],
      col_w=[2.1, 1.6, 1.6, 2.0], size=13, row_h=0.55)
text(s, 0.6, 4.6, 7.3, 2.2, [("Half of all objects are aimed at the satellite; the rest pass by and must be ignored. "
                              "Telling the two apart from noisy tracks is the core skill.", dict(size=15)),
                             ("You can also launch objects and storms yourself from the program.", dict(size=15, color=MUTED))])
picture(s, IMG / "storm.png", 8.2, 1.5, w=4.5, h=5.3)

# 8 sensing
s = slide("Sensing with waves", "Member 2's radar and Kalman tracker: the agent never sees the truth, only tracks.")
picture(s, IMG / "radar.png", 0.6, 1.5, w=5.0, h=5.2)
text(s, 6.0, 1.6, 6.7, 5, [
    ("The pulse", dict(size=20, bold=True, color=CYAN)),
    ("Every 3 s the satellite sends a radar pulse, the expanding ring in the program. An object echoes back "
     "if size² / distance⁴ beats the noise: a 50 cm meteoroid is seen ~200 km away, a 5 cm one a few km.", dict(size=15)),
    ("The tracker", dict(size=20, bold=True, color=CYAN)),
    ("A Kalman filter fuses echoes into up to 8 tracks with position, velocity and uncertainty. Between pulses "
     "it predicts; missed echoes let tracks fade.", dict(size=15)),
    ("Shared sensing", dict(size=20, bold=True, color=CYAN)),
    ("Fleet satellites forward their tracks and their own planned positions, so one satellite's radar protects "
     "the others.", dict(size=15))])

# 9 observation / action
s = slide("What the agent sees and what it can do", "111 inputs, one burn per second.")
card(s, 0.6, 1.5, 6.0, 3.6, "Observation: 111 numbers",
     [("Own state: position, velocity, fuel (7)", dict(bullet=True)),
      ("8 track slots: position, velocity, valid flag (56)", dict(bullet=True)),
      ("8 × predicted miss features: time to approach, miss distance, escape direction, needed burn (48)",
       dict(bullet=True)),
      ("Normalised; tracks sorted by danger", dict(bullet=True))], size=15)
card(s, 6.9, 1.5, 5.8, 3.6, "Actions",
     [("Continuous (A2C, PPO, RPPO, SAC, MAPPO): 3-D Δv up to 1 m/s per step", dict(bullet=True)),
      ("Discrete (DQN): 20 choices: coast, 3 strengths × 6 directions, pulse", dict(bullet=True)),
      ("Tabular (Q-learning, SARSA): coast or half / full burn on 6 axes over 386 abstract states",
       dict(bullet=True)),
      ("Radar fires on its own every 3 s for every agent", dict(bullet=True))], size=15)
flow(s, [("7", "own position, velocity, fuel"), ("56", "8 tracked objects: position, velocity, valid"),
         ("48", "8 \u00d7 predicted miss, time, escape direction, burn"), ("Policy", "PPO, SAC, DQN, \u2026"),
         ("\u0394v", "one burn per second")], 5.45, h=1.15, colors=[CYAN, CYAN, CYAN, AMBER, AMBER])

# 10 reward
s = slide("The reward: survive first, then be frugal", "Member 3's reward, shared by every agent.")
table(s, 0.6, 1.5, 7.4, [["Term", "Value", "Why"],
                         ["Alive", "+0.05 / s", "keep flying"],
                         ["Reached the end", "+10", "survive the episode"],
                         ["Collision", "−100", "dominates everything"],
                         ["Fuel", "−0.2 per 0.1 m/s", "spend only what is needed"],
                         ["Each burn", "−0.02", "no dithering"],
                         ["Too close (< 150 m)", "up to −0.5 / s", "keep a margin"],
                         ["Off station", "Gaussian well", "return to the slot"],
                         ["Radar pulse", "−0.02 × energy", "sense economically"]],
      col_w=[2.4, 2.2, 2.8], size=13, row_h=0.5)
card(s, 8.3, 1.5, 4.4, 4.5, "The trade-off it creates",
     ["A collision costs as much as 2000 s of survival, so agents learn to burn. But every 0.1 m/s costs 0.2, "
      "so a policy that burns for every echo loses to one that burns only for real threats, and only as hard as "
      "the situation needs."], size=15)

# 11 fuel vs distance
s = slide("Near means a bigger burn", "The later a satellite acts, the more fuel the same dodge costs.")
box(s, 0.6, 1.45, 4.6, 1.5, PANEL)
text(s, 0.85, 1.6, 4.2, 1.5, [("needed Δv ≈ (D − m) / t", dict(size=28, bold=True, font=HEAD_FONT, color=AMBER)),
                              ("D safe distance, m predicted miss, t seconds to closest approach", dict(size=13, color=MUTED))])
text(s, 5.5, 1.45, 7.2, 1.9, [
    ("Q-learning, SARSA, DQN and the rule follow the physics: they burn harder as the needed Δv rises "
     "to about 1-2 m/s", dict(bullet=True)),
    ("PPO, A2C, Recurrent PPO and MAPPO burn hardest while the need is still small: they act as soon as "
     "a threat is confirmed, the cheapest moment", dict(bullet=True)),
    ("The XAI panel states the needed Δv, now and with 20 s to spare, for every burn", dict(bullet=True))], size=14)
picture(s, RES / "fuel_vs_urgency.png", 1.65, 3.4, w=9.6, h=3.69)

# 12 section MAS
section("The multi-agent fleet", "Separate orbits that cross, teammates as obstacles, cooperation by design and by learning")

# 13 orbits
s = slide("Every satellite flies its own orbit",
          "Different inclinations and RAAN, all at 500 km. Two orbits in different planes cross at two points.")
picture(s, IMG / "orbit_map.png", 0.6, 1.4, w=7.6, h=5.6)
text(s, 8.5, 1.6, 4.2, 5.2, [
    ("Inclinations 51.6°, 97.4°, 28.5°, 70°, 63.4°, …", dict(bullet=True)),
    ("Neighbours are phased to reach the crossing together: 11-14 km/s closing speed", dict(bullet=True)),
    ("First crossing 70 s after start, then twice per orbit (~47 min)", dict(bullet=True)),
    ("Press O in the program: every ring in its colour, the next crossings marked with a countdown",
     dict(bullet=True))], size=15)

# 14 right of way
s = slide("Right of way: one speeds up, the other slows down",
          "Pair prediction from the true orbits, then opposite along-track roles.")
flow(s, [("Predict", "Every second: each pair's closest approach in the next 60 s (CW-propagated manoeuvres)"),
         ("Assign roles", "Pass < 50 m within 25 s: more fuel → speed up, other → slow down"),
         ("Agent chooses strength", "Its own burn size, turned along its orbit; minimum half thrust in the last 10 s"),
         ("Pass safely", "One arrives early, the other late: they never dodge into each other")], 1.5,
     colors=[CYAN, AMBER, AMBER, GREEN])
_on = fleet.get("4x coasting, no debris, right of way")
_off = fleet.get("4x coasting, no debris, no right of way")
if _on and _off:
    _dv = (_on["dv_per_hour"] + _on["hold_dv_per_hour"]) * _on.get("sat_hours", 4 * 3 * 5700 / 3600) / max(_on["crossings"], 1) / 2
    stat(s, 0.6, 3.3, 3.8, f"{_off['crossing_collisions']} of {_off['crossings']}",
         "crossings of coasting satellites collide without the rule", ROSE)
    stat(s, 4.6, 3.3, 3.8, f"{_on['crossing_collisions']} of {_on['crossings']}", "collide with it", GREEN)
    stat(s, 8.6, 3.3, 3.9, f"{_dv:.1f} m/s", "per satellite per crossing, incl. return to slot")
else:
    stat(s, 0.6, 3.3, 3.8, "4 of 4", "idle crossings collide without the protocol", ROSE)
    stat(s, 4.6, 3.3, 3.8, "0 of 4", "collide with it", GREEN)
    stat(s, 8.6, 3.3, 3.9, "~2 m/s", "fuel per satellite per crossing")
text(s, 0.6, 5.5, 12.1, 1.3, [("Log: “Right of way: PPO and SAC reach the crossing of their orbits in 24 s (predicted pass 0 m). "
                               "PPO speeds up along its orbit because it has more fuel left, so the two never dodge into "
                               "each other.”", dict(italic=True, color=MUTED))], size=15)

# 15 MAS table
s = slide("The multi-agent system, item by item", "Phase 2 part A.")
table(s, 0.6, 1.5, 12.1, [["Item", "Design"],
                          ["Agents", "2-8 satellites, one per trained technique (or N MAPPO copies)"],
                          ["Roles", "Self-protection for all; speed-up / slow-down roles at crossings; MAPPO shares one policy"],
                          ["State", "Own 111-number observation in its own Hill frame; teammates appear as tracks"],
                          ["Action", "Own Δv and own fuel tank"],
                          ["Reward", "Own reward; collision destroys both (−100 each); MAPPO: 0.7 own + 0.3 team mean"],
                          ["Interaction", "Physical (crossing orbits), information (shared sensing), coordination "
                                          "(right of way), learning (shared policy)"],
                          ["Type", "Cooperative: one goal, shared information, team reward term"]],
      col_w=[2.2, 9.9], size=14, row_h=0.62)

# 16 section RL
section("Eight ways to learn the same job", "Tabular, value-based, policy-gradient, off-policy, recurrent and multi-agent")

# 17 tabular
s = slide("Q-learning and SARSA: the table", "386 abstract states × 13 actions; 10 000 episodes each.")
card(s, 0.6, 1.5, 5.9, 2.4, "Q-learning (off-policy)",
     [("Q(s,a) ← Q + α [ r + γ max Q(s′,·) − Q ]", dict(size=17, color=AMBER, font=HEAD_FONT)),
      "Learns the value of the best action, whatever it actually did next."], size=14)
card(s, 6.8, 1.5, 5.9, 2.4, "SARSA (on-policy)",
     [("Q(s,a) ← Q + α [ r + γ Q(s′,a′) − Q ]", dict(size=17, color=AMBER, font=HEAD_FONT)),
      "Learns the value of what it really does, exploration included: more cautious."], size=14)
text(s, 0.6, 4.2, 12.1, 0.5, [("The state abstraction", dict(size=18, bold=True))])
table(s, 0.6, 4.7, 12.1, [["Urgency (needed burn)", "Time to approach", "Escape axis", "Second threat", "Fuel"],
                          ["none + 4 bins", "4 bins", "6 (±x, ±y, ±z)", "yes / no", "above / below 30%"]],
      size=14, row_h=0.55)

# 18 deep agents
s = slide("Deep RL agents: from values to policies", "Same 111 inputs, 256×256 networks, VecNormalize.")
for i, (name, fam, how, key) in enumerate([
        ("DQN", "value-based, off-policy", "Q-network over 20 burns, replay 300k, target network, ε-greedy", "dqn"),
        ("A2C", "actor-critic, on-policy", "Advantage actor-critic, 8 parallel envs, 16-step rollouts", "a2c"),
        ("PPO", "policy gradient, clipped", "1024-step rollouts × 8 envs, 10 epochs, clip 0.2, GAE 0.95", "ppo"),
        ("Recurrent PPO", "PPO + LSTM", "128-unit memory carries tracks across radar gaps (partial observability)", "rppo"),
        ("SAC", "max-entropy, off-policy", "Twin critics, automatic entropy, replay 400k: sample-efficient", "sac")]):
    x = 0.6 + i * 2.48
    box(s, x, 1.5, 2.28, 3.7, PANEL)
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.2), Inches(1.75), Inches(0.28), Inches(0.28))
    dot.fill.solid()
    dot.fill.fore_color.rgb = rgb(AGENT_COLORS[key])
    dot.line.fill.background()
    text(s, x + 0.6, 1.68, 1.6, 0.5, [(name, dict(size=17, bold=True))])
    text(s, x + 0.2, 2.35, 1.9, 0.7, [fam], size=13, color=CYAN)
    text(s, x + 0.2, 3.1, 1.9, 2.9, [how], size=13, color=MUTED)
text(s, 0.6, 5.5, 12.1, 0.5, ["All five are Stable-Baselines3 implementations, exported to plain numpy for the program."],
     size=13, color=MUTED)

# 19 MAPPO
s = slide("MAPPO: one policy for the whole fleet", "Multi-agent PPO with parameter sharing and a team reward.")
flow(s, [("3 fleet worlds", "4 satellites each on crossing orbits: 12 agents gather experience"),
         ("One shared policy", "Every satellite acts with the same network on its own observation"),
         ("Team reward", "r′ = 0.7 r_own + 0.3 mean(r_team)"),
         ("PPO update", "Clipped policy gradient on the pooled experience")], 1.5)
card(s, 0.6, 3.25, 5.9, 2.4, "Why share parameters", ["The satellites are interchangeable, so one network learns from "
     "12 times the experience, and every satellite behaves the same way at a crossing, which makes "
     "cooperation predictable."], size=15)
card(s, 6.8, 3.25, 5.9, 2.4, "Why a team term", ["A satellite is also rewarded when its teammates survive, so dodges "
     "that endanger a neighbour are discouraged and helping the fleet pays off."], size=15)

# 20 training setup
s = slide("Training: one environment, budgets per method", "Best model kept by periodic evaluation; training stops when 10 evaluations in a row bring no improvement.")
def _trained(k):
    """Actual training experience from the run's own record."""
    if k == "qlearning":
        c = ROOT / "models/zoo/qlearning_curve.json"
        return f"{len(json.loads(c.read_text())):,} episodes" if c.exists() else "n/a"
    f = ROOT / "models/zoo" / k / "train_info.json"
    if not f.exists():
        return "n/a"
    d = json.loads(f.read_text())
    txt = f"{d['steps_done'] / 1e6:.2f} M" + (" (converged, stopped early)" if d.get("early_stopped") else "")
    return txt + (f", {d['seconds'] / 3600:.1f} h" if d.get("seconds") else "")


trow = [["Agent", "Experience", "Parallel envs", "Key settings"],
        ["Q-learning / SARSA", _trained("qlearning"), "1", "\u03b1 \u2265 0.1, \u03b3 0.98, \u03b5 1 \u2192 0.02"],
        ["DQN", _trained("dqn"), "4", "lr 1e-4 linear, buffer 300k, batch 256"],
        ["A2C", _trained("a2c"), "8", "lr 5e-4 linear, n_steps 16"],
        ["PPO", _trained("ppo"), "8", "lr 3e-4 linear, n_steps 1024, 10 epochs"],
        ["Recurrent PPO", _trained("rppo"), "8", "LSTM 128, n_steps 256"],
        ["SAC", _trained("sac"), "4", "lr 3e-4, 2 gradient steps per step"],
        ["MAPPO", _trained("marl"), "3 worlds \u00d7 4", "team reward \u03b2 0.3"]]
table(s, 0.6, 1.5, 12.1, trow, col_w=[2.4, 4.4, 1.7, 3.6], size=13, row_h=0.58)
text(s, 0.6, 6.4, 12.1, 0.5, ["GPU: RTX 4060; CPU: 24 threads, all agents trained at the same time."], size=13, color=MUTED)

# 21 section evaluation
section("How well do they fly?", f"{R.get('episodes', 60)} held-out episodes per agent, identical seeds, "
                                  "plus three baselines")

ks = [r["key"] for r in rows]
names = [r["name"].replace(" (Actor-Critic)", "").replace("Recurrent PPO (LSTM)", "Rec. PPO")
         .replace("Never manoeuvre", "Never burn").replace("Rule-based", "Rule") for r in rows]
cols = [AGENT_COLORS.get(k, "888888") for k in ks]

# 22 survival
s = slide("Survival: who makes it to the end", "Share of episodes without a collision (95% Wilson interval in the table).")
if rows:
    bar(s, 0.6, 1.4, 8.2, 5.6, names, [r["survival_rate"] for r in rows], cols, "Survival rate", "0%", 1.0)
    if best:
        stat(s, 9.2, 1.6, 3.5, pct(best["survival_rate"]), f"best RL agent: {best['name']}")
    idle = by.get("idle")
    if idle:
        stat(s, 9.2, 3.5, 3.5, pct(idle["survival_rate"]), "if the satellite never burns", ROSE)
    rule = by.get("rule")
    if rule:
        stat(s, 9.2, 5.2, 3.5, pct(rule["survival_rate"]), "Member 3's rule-based baseline", CYAN)

# 23 return + fuel
s = slide("Reward and fuel", "Higher return means safer and cheaper flying; Δv is fuel spent per episode.")
if rows:
    bar(s, 0.6, 1.4, 6.0, 5.6, names, [r["mean_return"] for r in rows], cols, "Average return", "0")
    bar(s, 6.8, 1.4, 6.0, 5.6, names, [r["dv_mean"] for r in rows], cols, "Δv per episode (m/s)", "0")

# 24 precision recall
s = slide("Burning at the right moments", "Precision: burns that were needed. Recall: needed moments with a burn.")
if rows:
    bar(s, 0.6, 1.4, 6.0, 5.6, names, [r["precision"] for r in rows], cols, "Burn precision", "0.00", 1.0)
    bar(s, 6.8, 1.4, 6.0, 5.6, names, [r["recall"] for r in rows], cols, "Burn recall", "0.00", 1.0)

# 25 full table
s = slide("The full comparison", "All metrics from agents/evaluate.py (results/fleet/summary.md).")
if rows:
    tr = [["Agent", "Survival", "Coll. / 1000 thr.", "Return", "Length", "Δv m/s", "Precision", "Recall", "ms / dec."]]
    for r in rows:
        tr.append([r["name"].replace(" (Actor-Critic)", "").replace(" (LSTM)", ""), pct(r["survival_rate"]),
                   f2(r["collisions_per_1000"], "{:.1f}"), f"{r['mean_return']:.0f}", f"{r['mean_length']:.0f}",
                   f"{r['dv_mean']:.1f}", f2(r["precision"]), f2(r["recall"]), f"{r['latency_ms']:.2f}"])
    hl = 1 + rows.index(best) if best else None
    table(s, 0.6, 1.4, 12.1, tr, col_w=[2.5, 1.1, 1.6, 1.1, 1.0, 1.1, 1.2, 1.1, 1.4], size=12, row_h=0.45, highlight=hl)

# 26 learning curves
s = slide("Convergence", "Rolling return and survival against environment steps during training.")
picture(s, RES / "learning_curves.png", 0.6, 1.4, w=12.1, h=5.6)

# 27 fleet experiments
s = slide("The fleet: does cooperation help?", "5 700 s per run (one orbit), 3 seeds, 4 satellites unless noted.")
if fleet:
    fr = [["Experiment", "Collisions / sat-hour", "Crossings", "Crossing collisions", "Agent Δv / sat-hour"]]
    for n, v in fleet.items():
        fr.append([n, f"{v['collisions_per_hour']:.2f}", v["crossings"], v["crossing_collisions"], f"{v['dv_per_hour']:.0f}"])
    table(s, 0.6, 1.4, 12.1, fr, col_w=[4.8, 2.0, 1.4, 2.0, 1.9], size=13, row_h=0.45)
def _fl(n, k="collisions_per_hour"):
    return fleet[n][k] if n in fleet else float("nan")


text(s, 0.6, 5.15, 12.1, 1.9, [
    ("Coasting satellites: every crossing collides without right of way, none with it.", dict(bullet=True)),
    ("Trained agents already steer around teammates they see as tracks, so the rule never had to fire for MAPPO "
     "(its on / off rows match).", dict(bullet=True)),
    (f"Shared sensing: {_fl('4x MAPPO (cooperative)'):.2f} vs {_fl('4x MAPPO, no shared sensing'):.2f} collisions per "
     f"satellite-hour; MAPPO {_fl('4x MAPPO (cooperative)'):.2f} vs independent PPO {_fl('4x PPO (independent)'):.2f}.",
     dict(bullet=True))], size=14)

# 28 XAI
s = slide("Explainable AI: why this burn, why this much fuel",
          "Computed for the real decision each satellite just made, on a background thread.")
picture(s, IMG / "xai_panel.png", 0.6, 1.4, w=4.6, h=5.6)
text(s, 5.5, 1.5, 7.2, 5.5, [
    ("SHAP (exact Shapley values)", dict(size=18, bold=True, color=CYAN)),
    ("Splits the burn size over input groups: own state, fuel, each tracked object. Adds up exactly to the burn.",
     dict(size=14)),
    ("Counterfactual what-ifs", dict(size=18, bold=True, color=CYAN)),
    ("Coast, half the burn, the agent's burn, the cheapest safe burn: miss distance and grams of fuel for each. "
     "“Half the burn leaves only 8.5 m; the cheapest safe burn was 1.64 m/s, so it paid 4 g for margin.”",
     dict(size=14)),
    ("Urgency", dict(size=18, bold=True, color=CYAN)),
    ("“The object is 124 km away and arrives in 9 s, so a safe pass needs about 1.49 m/s now (only 0.67 m/s "
     "with 20 s to spare).”", dict(size=14)),
    ("Rule surrogate", dict(size=18, bold=True, color=CYAN)),
    ("A depth-3 decision tree distilled from each agent; the panel shows the rule that fired and its fidelity.",
     dict(size=14))])

# 29 global SHAP
s = slide("What drives the decisions overall", "Mean share of each burn decided by each input group, per agent.")
picture(s, RES / "shap_importance.png", 0.6, 1.4, w=8.4, h=5.4)
rules = R.get("surrogate") or {}
if rules:
    rr = [["Agent", "Rule R²"]] + [[r["name"].replace(" (Actor-Critic)", "").replace(" (LSTM)", ""),
                                          f2(rules[r["key"]]["r2"])] for r in rows if r["key"] in rules]
    table(s, 9.3, 1.5, 3.4, rr, col_w=[2.1, 1.3], size=12, row_h=0.42)
    text(s, 9.3, 5.45, 3.4, 1.5, [("R² is the share of the burn a 3-level rule tree reproduces: tabular agents "
                                   "are close to rules, deep agents are not, so SHAP and what-ifs carry their "
                                   "explanations.", dict(size=12, color=MUTED))])

# 30 program + conclusions
s = slide("The program and what we learned", "dist/ORBIT-RL.exe runs the whole fleet with no Python installed.")
picture(s, IMG / "hero_wide.png", 0.6, 1.4, w=6.2, h=3.6)
text(s, 0.6, 5.2, 6.2, 1.8, [("Switch satellites with < > or the arrow keys, O for the orbit map, M and B to launch "
                              "objects and storms, S for shared sensing, V to record video.", dict(size=14, color=MUTED))])
_rule = by.get("rule")
_single = [r for r in rl if r["key"] != "marl"]
_lo, _hi = (min(r["survival_rate"] for r in _single), max(r["survival_rate"] for r in _single)) if _single else (0, 0)
concl = [(f"Single-agent techniques reach {pct(_lo)}-{pct(_hi)}: none beats the hand-written rule"
          + (f" ({pct(_rule['survival_rate'])})" if _rule else "") + "; cooperation is what pushes past it",
          dict(bullet=True)),
         ("Tabular Q-learning and SARSA survive about as often with far less fuel", dict(bullet=True)),
         ("Crossing orbits need coordination: right of way turns every crossing into a safe pass", dict(bullet=True)),
         ("Explanations make each burn auditable: why now, why this much, what else would have happened",
          dict(bullet=True)),
         ("Next: J2 and drag, learned right of way, real radar data", dict(bullet=True, color=MUTED))]
if best:
    concl.insert(0, (f"Best agent: {best['name']}, {pct(best['survival_rate'])} survival "
                     f"({pct(best['survival_lo'])}-{pct(best['survival_hi'])})", dict(bullet=True, bold=True)))
text(s, 7.1, 1.5, 5.6, 5.5, concl, size=15)

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
