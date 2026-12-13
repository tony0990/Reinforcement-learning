# ORBIT-RL: how to run it

## The program, no Python needed
Double-click `ORBIT-RL.exe`. The first start unpacks for about 30 seconds; after that it opens a
1740 × 880 window with every trained agent flying its own satellite.

| Control | Action |
|---|---|
| `<` `>` buttons, Left / Right, Tab, 1-8, number chips, or a row in the panel | switch satellite |
| O, or click the small globe | orbit map: every orbit around the Earth, the next crossings with a countdown |
| M, or click in space | throw a meteoroid at the followed satellite (a click picks the direction) |
| B | meteor storm across the whole fleet |
| S | shared sensing on / off |
| [ and ] | radar wave every fewer / more seconds |
| N | day / night |
| C | camera view (chase, top down, front, behind, side, below) |
| F | auto-follow the satellite about to be hit |
| P | pause |
| V | start / stop recording to MP4 (recordings/) |
| R | restart with a new seed |
| Esc | quit |

Command line options: `ORBIT-RL.exe --agents ppo,sac,marl --seed 3 --seconds 60 --record run.mp4`.

## From source (Python 3.10)
    pip install -r requirements.txt
    python app.py

Train, export, evaluate and rebuild:

    python -m agents.zoo --algo ppo          (and a2c, rppo, sac, dqn)
    python -m agents.tabular --algo q --episodes 10000     (and --algo sarsa)
    python -m agents.marl --steps 1500000 --worlds 3
    python -m agents.export --check
    python -m xai.surrogate
    python -m agents.evaluate                 tables and plots in results/fleet/
    python docs/take_screenshots.py
    python docs/make_presentation.py          docs/ORBIT-RL_presentation.pptx
    python build_exe.py                       dist/ORBIT-RL.exe

Tests:

    python -m pytest tests -q
    cd orbit_rl_member3_repo_branch && python -m pytest tests -q

The whole project (idea, logic, file structure, models and their comparison) is explained in
PROJECT_WORKFLOW.md.
