# ORBIT-RL: project workflow

ORBIT-RL teaches satellites to protect themselves. Each one flies its own orbit 500 km above
the Earth. It sends out a radar pulse every few seconds to find meteoroids, debris and other
satellites. When something is on a collision course, the satellite fires its thrusters just
enough to let the object pass at a safe distance. It must not waste fuel, because every gram it
burns shortens its life.

Eight reinforcement-learning agents learn this job. Each one is a different technique:
Q-learning, SARSA, DQN, A2C, PPO, recurrent PPO, SAC and multi-agent PPO. They fly together as
a fleet in one simulated world, where their orbits cross and they also have to avoid each
other. Every decision any satellite makes is explained live, in plain words, on the left of the
screen.

```
python app.py                 the program (or dist/ORBIT-RL.exe, no Python needed)
python -m agents.evaluate     the comparison of all agents -> results/fleet/
```

---

## 1. The idea in one picture

```
            radar pulse every 3 s                      Kalman tracker
   (wave) ───────────────────────────▶ detections ───────────────────▶ tracks (position, velocity)
     ▲                                                                       │
     │                                                                       ▼
 satellite ◀── burn (Δv, fuel) ◀── burn gate ◀── RL policy ◀── observation (own state + 8 tracks
     │                             (safety)                         + predicted miss features)
     ▼                                                                       ▲
 orbit (Clohessy-Wiltshire) ── threats: meteoroids, debris, other satellites ┘
     │
     └─▶ reward: survive, don't collide, keep the slot, use little fuel and few pulses
```

| Question | Answer in ORBIT-RL |
|---|---|
| What does the agent see? | Its own position, velocity and fuel, plus up to 8 tracked objects. A track is a position and velocity estimated by a radar and a Kalman filter, so it is noisy and appears only after detection. For each track it also sees the predicted miss distance, the time to closest approach and the escape direction: 111 numbers in all. |
| What can it do? | Fire its thrusters: a 3-D Δv of up to 1 m/s per second (continuous agents), or one of 20 burns (discrete agents). The radar fires on its own every 3 s. |
| What does it want? | To survive the episode (600 s): +0.05 per second alive, +10 at the end, −100 for a collision. It also pays for fuel (−0.2 per 0.1 m/s), for each burn (−0.02), for flying close to objects (up to −0.5 per second within 150 m) and for drifting from its slot (Member 3's reward). |
| Why RL? | The threats come from random directions at 1–72 km/s, the radar is noisy, the tracks arrive late and fuel is limited. No fixed rule is best everywhere, so the policy learns when a burn is worth its fuel. |

### Meteoroid avoidance: sense, decide, burn

1. **Sense with waves.** The radar sends a pulse (the expanding ring in the app) every 3 seconds.
   An echo comes back from an object if its radar cross-section, size² / distance⁴, is above the
   noise. A 50 cm meteoroid is seen from about 200 km, a 5 cm grain only from a few km. Member 2's
   Kalman filter turns the echoes into tracks. With shared sensing, satellites also pass their
   tracks to each other.
2. **Predict.** For every track the observation includes where it will pass (the miss distance),
   when (the time to closest approach) and which way is out (the escape direction).
3. **Decide how hard to burn.** The burn needed to push a pass from *m* metres out to a safe
   distance *D*, starting *t* seconds before closest approach, is about (D − m) / t. A far object
   (large *t*) costs a small burn; a near one (small *t*) costs a big one. The agents learned this
   from the reward. The XAI panel states it for every burn, for example: "*The object is 124 km
   away and arrives in 9 s, so a safe pass needs about 1.49 m/s now (only 0.67 m/s with 20 s to
   spare): the nearer, the harder it burns.*" The `fuel_vs_urgency.png` plot measures it for every
   agent.
4. **Burn gate (safety).** A thruster can fire only while some track is predicted to pass within
   50 m in the next 20 s. This removes the reflex of burning just in case, while the policy
   still decides the size and direction of the burn.
5. **Fuel.** Every burn takes mass out of the tank by the rocket equation (Tsiolkovsky, Isp 220 s).
   With an empty tank the satellite can no longer dodge.

### Satellite-to-satellite avoidance: right of way

The satellites fly different orbital planes (inclinations 51.6°, 97.4°, 28.5°, 70°, … and
different RAAN). Two orbits in different planes cross at two points, and neighbouring
satellites are phased to reach a crossing together. This is the hardest kind of conjunction:
11–14 km/s closing speed. The first one comes 70 s after the start, then twice per orbit
(about every 47 minutes).

* **Prediction.** Every second the world predicts each pair's closest approach in the next
  minute. It uses the true orbits plus each satellite's own manoeuvres, propagated with
  Clohessy-Wiltshire. The teammate appears in the other satellite's object list as a
  straight-line encounter through that point. This is the short-term encounter model used in
  real conjunction screening, so every agent treats a crossing satellite like any other fast
  object.
* **Right of way.** If a pair will pass closer than 50 m within 25 s, the fleet protocol gives
  them opposite roles along their orbits. The satellite with more fuel speeds up (burns forward,
  +along-track) and the other slows down (burns backward). One reaches the crossing early and the
  other late, so they never dodge into each other. Each RL agent still chooses how hard to burn.
  In the last 10 s, while the pass is still under 25 m, each satellite burns at least half thrust.
  The log says, for example: "*Right of way: PPO and SAC reach the crossing of their orbits in
  24 s (predicted pass 0 m). PPO speeds up along its orbit because it has more fuel left, so the
  two never dodge into each other.*"
* **Result.** Without the protocol, every crossing of two idle satellites is a collision. With
  it, every crossing passes at 19–112 m for about 2 m/s per satellite
  (`tests/test_fleet.py::test_right_of_way_...`).
* **Station keeping.** Between threats, an autopilot slowly steers each satellite back to its
  reference orbit over about 400 s, at no more than 0.05 m/s per step. Its fuel is counted.

---

## 2. Team and modules

| Member | Role | Main code |
|---|---|---|
| 1 | Simulation core, rendering, threats (+ baselines, learnability check) | `env/`, `threats/`, `render/`, `configs/`, `demo.py` |
| 2 | Active sensing, tracking and safety shield | `sensing/`, `tracking/`, `safety/`, `member2.py` |
| 3 | Reward, rule-based baseline, evaluation suite | `orbit_rl_member3_repo_branch/` (`rewards/`, `baselines/`, `eval/`) |
| 4 | PPO (standard and recurrent), curriculum | `agents/ppo.py`, `agents/ppo_recurrent.py`, `training/` |
| 5 | SAC, DQN, hyperparameter study | `agents/sac.py`, `agents/dqn.py`, `wrappers/`, `tuning/` |
| Phase 2/3 additions | Fleet (multi-agent), every RL technique, MARL, XAI, evaluation, program and .exe | `fleet/`, `agents/zoo.py`, `agents/tabular.py`, `agents/marl.py`, `agents/runtime.py`, `agents/export.py`, `agents/evaluate.py`, `xai/`, `render/fleet_view.py`, `app.py`, `build_exe.py` |

The interfaces between members (from the team plan) are all in use:
`ThreatGenerator.spawn`, `Sensor.scan`, `Tracker.update`, `SafetyShield.filter`,
`reward(prev, action, state, info)`, and the step info dict (`dv`, `fuel_left`, `min_miss`,
`collision`, `pulses`).

### File structure

```
RL project/
├── app.py                    the program: fleet world, one satellite per trained agent, XAI log, controls
├── build_exe.py              builds dist/ORBIT-RL.exe (PyInstaller, numpy-only runtime)
├── PROJECT_WORKFLOW.md       this file
├── docs/                     presentation generator (make_presentation.py), screenshots, the .pptx
├── README.md, RUN_GUIDE.md   quick start
├── DESIGN.md                 the program's visual tokens: colours, type, layout
├── configs/                  YAML scenarios: default, easy, attack, curriculum, fleet (the one everything is trained on)
├── env/                      Member 1: OrbitEnv (Gymnasium), CW dynamics, Tsiolkovsky fuel, interfaces
├── threats/generator.py      Member 1: meteoroids (up to 72 km/s), debris (7-15 km/s), showers, sizes
├── sensing/                  Member 2: radar pulse model (size^2/d^4 return), adaptive energy
├── tracking/kalman.py        Member 2: Kalman tracker (detections -> tracks)
├── safety/                   Member 2: collision predictor, safety shield variants
├── member2.py                Member 2: Member2Env = OrbitEnv + sensor + tracker (+ optional shield)
├── wrappers/                 Member 5 + additions: DiscreteActions(20), MissFeatures, BurnGate, AutoPulse, fuel limit, scaling
├── fleet/
│   ├── common.py             the one environment recipe every agent shares; crossing-satellite generator
│   └── world.py              FleetWorld: separate orbits, conjunction prediction, right of way, station keeping
├── agents/
│   ├── zoo.py                trains DQN, A2C, PPO, recurrent PPO, SAC (SB3) on the shared env
│   ├── tabular.py            Q-learning and SARSA (own implementation, discretised state)
│   ├── marl.py               MAPPO: parameter-shared PPO over the fleet, team reward
│   ├── export.py             SB3 models -> numpy weights (models/policies/*.npz), checked against SB3
│   ├── runtime.py            numpy inference for every agent (used by the app and the .exe)
│   ├── evaluate.py           test and comparison of all agents -> results/fleet/
│   └── ppo.py, ppo_recurrent.py, sac.py, dqn.py, common.py   Members 4 and 5's original agents
├── xai/
│   ├── explain.py            exact SHAP over feature groups, counterfactual what-ifs, urgency, plain sentences
│   └── surrogate.py          depth-3 decision-tree rules distilled from each agent (+ fidelity)
├── render/
│   ├── renderer.py           Member 1's 3-D renderer: Earth, views, HUD, pulse wave, plume, slow motion
│   ├── fleet_view.py         fleet version: switcher, orbit map, XAI panel, crossing markers
│   ├── earth.py, satellite.py, effects.py   textured Earth with day/night, satellite mesh, explosions
│   └── recorder.py           MP4/GIF recording, trajectory record and replay
├── orbit_rl_member3_repo_branch/   Member 3: rewards/, baselines/rule_based.py, eval/ (metrics, runner, probe)
├── training/, tuning/, validation/  Members 2/4/5's training, curriculum, sweeps and audits
├── models/zoo/<algo>/        trained models, monitors, evaluations, logs
├── models/policies/          exported numpy policies + surrogate rules (what the app loads)
├── results/fleet/            comparison tables (summary.md / .csv / results.json) and plots
└── tests/                    unit and integration tests (pytest)
```

---

## 3. Workflow: from simulation to program

```
configs/fleet.yaml
      │
      ▼
fleet/common.make_env(kind)            Member2Env (radar + Kalman) → OrbitReward (Member 3)
      │                                → BurnGate → MissFeatures → AutoPulse(3) | DiscreteActions(20)
      ├── agents/zoo.py      DQN 3M · A2C 3.5M · PPO 2.3M · RPPO 2M · SAC 0.8M steps (SB3, VecNormalize, early stop on eval plateau, best model kept)
      ├── agents/tabular.py  Q-learning, SARSA (10 000 episodes each)
      └── agents/marl.py     MAPPO on FleetVecEnv (3 worlds × 4 satellites, team reward β = 0.3)
      │
      ▼
agents/export.py   →  models/policies/*.npz  (numpy weights + observation normaliser, checked ≤ 1e-6 vs SB3)
xai/surrogate.py   →  models/policies/*_rules.json  (decision-tree rules + fidelity)
      │
      ├──▶ agents/evaluate.py → results/fleet/ (tables, plots)
      └──▶ app.py / dist/ORBIT-RL.exe  (FleetWorld, one satellite per agent, live XAI)
```

Commands:

```
pip install -r requirements.txt
python -m agents.zoo --algo ppo            # likewise a2c, rppo, sac, dqn
python -m agents.tabular --algo q --episodes 10000     # and --algo sarsa
python -m agents.marl --steps 1500000 --worlds 3
python -m agents.export --check
python -m xai.surrogate
python -m agents.evaluate
python app.py                              # or: python build_exe.py → dist/ORBIT-RL.exe
python -m pytest tests -q
```

---

## 4. The multi-agent system (Phase 2, part A)

| Item | Design |
|---|---|
| Agents | 2–8 satellites, one per trained technique (the app defaults to all the trained ones), or N copies of MAPPO for the cooperative tests. |
| Roles | Every satellite protects itself and its teammates. At a crossing, the right-of-way protocol gives one the "speed up" role and the other "slow down". In MAPPO all satellites share one policy and each is rewarded partly for the team. |
| State | Each satellite has its own 111-number observation in its own Hill frame. Teammates appear as tracked objects (5 m, kind "satellite"). |
| Action | Each satellite has its own Δv (continuous or discrete) and its own fuel tank. |
| Reward | Member 3's reward per satellite. Two satellites that collide are both destroyed (−100 each). In MAPPO: r_i' = 0.7 r_i + 0.3 mean(r). |
| Interaction | (1) Physical: crossing orbits make the satellites obstacles to each other. (2) Information: shared sensing passes every satellite's tracks and predicted positions to the rest of the fleet. (3) Coordination: the right-of-way protocol. (4) Learning: MAPPO trains one shared policy on the experience of the whole fleet. |
| Cooperative or competitive? | Cooperative: same goal, shared sensing, a shared team reward term in MAPPO, and no competition for resources. |

---

## 5. The RL techniques (Phase 2, part B)

| Technique | Family | How it learns here | Action space |
|---|---|---|---|
| Q-learning | Tabular, value-based, off-policy | Q(s,a) ← Q + α[r + γ max Q(s',·) − Q]. State is 386 discrete states: urgency × time to approach × escape axis × crowding × fuel. | 13 burns |
| SARSA | Tabular, value-based, on-policy | Same table, but the target uses the action actually taken next, Q(s',a'), so it learns the value of its own exploring policy and is more careful. | 13 burns |
| DQN | Deep value-based, off-policy | Q-network 256×256, replay buffer 300k, target network, ε-greedy | 20 burns |
| A2C (Actor-Critic) | Policy gradient with critic, on-policy | Synchronous advantage actor-critic, 8 envs, 16-step rollouts | continuous 3-D Δv |
| PPO | Policy gradient, clipped surrogate | 8 envs × 1024 steps, 10 epochs, clip 0.2, GAE 0.95 | continuous |
| Recurrent PPO | PPO + LSTM memory (128) | Remembers tracks across radar gaps (partial observability) | continuous |
| SAC | Off-policy max-entropy actor-critic | Twin Q-networks, automatic entropy, replay 400k | continuous |
| MAPPO (MARL) | Multi-agent PPO, parameter sharing | One policy for every satellite of 3 fleet worlds (12 satellites), team reward | continuous |

The comparison is fair because every agent:
* uses the same environment and wrappers (`fleet/common.py`);
* trains on the same scenario, `configs/fleet.yaml`, with crossing satellites mixed in;
* is tested on the same 60 held-out seeds (100000+);
* runs with the same radar schedule and the same burn gate.

The only differences are the learning algorithm and its action space.

---

## 6. Evaluation methods (Phase 2, part C)

`agents/evaluate.py` measures, using Member 3's metric definitions:

* **Average reward and episode length** (mean ± std over 60 test episodes).
* **Success rate**: share of episodes survived, with a 95 % Wilson interval. Also collisions per
  1000 threats.
* **Precision and recall** of the burn decision. A step is "dangerous" if coasting would lead to
  a pass under 20 m within 20 s (ground truth, never shown to the agent). Precision is the share
  of burns made while in danger; recall is the share of dangerous steps where the agent burned.
* **Resources**: Δv per episode, unnecessary manoeuvres, radar pulses.
* **Time**: inference time per decision, training steps and training wall time.
* **Convergence**: learning curves of return and survival against environment steps.
* **Fleet**: collisions per satellite-hour and crossing collisions in seven experiments:
  all agents together, MAPPO against independent PPO, shared sensing on and off, right of way
  on and off, and coasting satellites with no debris, right of way on and off (this isolates
  what the rule itself does).

---

## 7. Explainable AI (Phase 2/3, part D)

Three methods, all computed for the real decision each satellite just made. They run on a
background thread, so the program does not slow down.

1. **SHAP (exact Shapley values) over feature groups.** The inputs are grouped as own position,
   own velocity, fuel, and each tracked object. The burn size is the "payout". Every coalition is
   evaluated exactly (2^n, n ≤ 10), with absent groups set to a calm baseline. The values add up
   exactly to the burn size (tested). The panel shows, for example, that "*object in slot 1*"
   made up 1.73 m/s of a 1.73 m/s burn.
2. **Counterfactual what-ifs.** For each decision the panel tests coast, half the burn, the
   agent's burn and the cheapest safe burn in the same direction (found by bisection). For each
   it shows the miss distance and the fuel in grams. This answers *why this much fuel and not
   less*: "*Half the burn leaves only 8.5 m. The cheapest safe burn was 1.64 m/s, so it paid 4 g
   for extra margin (16 m)*". With the urgency estimate it also answers *why now*: "*… needs
   1.49 m/s now (only 0.67 m/s with 20 s to spare)*".
3. **Rule surrogate.** A depth-3 decision tree is fitted to each agent's burns, using readable
   features: miss distance, time to approach, speed, number of close objects and fuel. Its
   fidelity (R²) shows how much of the agent's behaviour simple rules capture. The panel shows
   the rule that fired.
4. **Global importance** (`results/fleet/shap_importance.png`): the mean share of the burn decided
   by each input group, over all of an agent's burns.

---

## 8. Results and model comparison

<!-- RESULTS -->
Source: `python -m agents.evaluate` → `results/fleet/summary.md`, `results.json` and the plots.
Single-agent test: 60 held-out episodes per agent, identical seeds. Fleet test: 5 700 s (one
orbit) × 3 seeds, 4 satellites unless noted.

### Single-agent comparison

| Agent | Survival (95 % CI) | Coll. / 1000 threats | Return | Length | Δv m/s | Precision | Recall | ms / decision | Training |
|---|---|---|---|---|---|---|---|---|---|
| Q-learning | 65 % (52-76) | 6.6 | −78.2 | 481 | 75.1 | 0.95 | 0.47 | 0.01 | 10 000 ep., 0.6 h |
| SARSA | 67 % (54-77) | 5.9 | −94.7 | 497 | 121.4 | 0.82 | 0.91 | 0.01 | 10 000 ep., 0.7 h |
| DQN | 52 % (39-64) | 10.9 | −87.6 | 425 | 75.1 | 0.86 | 0.71 | 0.36 | 3.0 M, 1.4 h |
| A2C | 58 % (46-70) | 7.1 | −110.4 | 464 | 176.1 | 0.55 | 0.49 | 0.36 | 3.5 M, 1.2 h (early stop) |
| PPO | 63 % (51-74) | 6.5 | −105.2 | 493 | 183.1 | 0.53 | 0.65 | 0.35 | 2.3 M, 0.9 h (early stop) |
| Recurrent PPO | 60 % (47-71) | 7.1 | −110.2 | 492 | 187.9 | 0.55 | 0.69 | 0.85 | 2.0 M, 2.7 h |
| SAC | 52 % (39-64) | 11.0 | −108.8 | 443 | 169.9 | 0.57 | 0.90 | 0.36 | 0.8 M, 2.0 h |
| **MAPPO** | **75 % (63-84)** | **3.9** | −98.4 | **517** | 182.8 | 0.54 | 0.62 | 0.36 | 1.5 M, 0.6 h |
| Rule-based (Member 3) | 68 % (56-79) | 4.9 | −94.3 | 519 | 139.5 | 0.60 | 0.74 | 6.97 | – |
| Never manoeuvre | 0 % (0-6) | 339.0 | −99.1 | 33 | 0.0 | – | 0.00 | – | – |
| Random | 2 % (0-9) | 52.2 | −125.9 | 178 | 66.2 | 0.86 | 0.93 | – | – |

### Fleet experiments

| Experiment | Collisions / sat-hour | Crossings | Crossing collisions | Agent Δv / sat-hour | Station-keeping Δv / sat-hour |
|---|---|---|---|---|---|
| All 8 agents, shared sensing + right of way | 4.34 | 7 | 0 | 761 | 96 |
| 4× MAPPO (cooperative) | 3.42 | 3 | 0 | 701 | 73 |
| 4× MAPPO, no shared sensing | 3.58 | 3 | 0 | 726 | 78 |
| 4× MAPPO, no right of way | 3.42 | 3 | 0 | 701 | 73 |
| 4× PPO (independent) | 3.74 | 5 | 0 | 768 | 81 |
| 4× coasting, no debris, right of way | 0.00 | 18 | **0** | 6 | 8 |
| 4× coasting, no debris, no right of way | 1.89 | 18 | **18** | 0 | 0 |

### What the comparison shows

* **MAPPO is the best agent**: 75 % survival and the fewest collisions per threat (3.9 per
  1000). It is the only learned agent above the rule-based baseline (68 %). The 95 % intervals
  overlap, so with 60 episodes this is a lead, not a proven difference.
* **No single-agent technique beats the hand-written rule** (52-67 %). The team reward and the
  12× pooled experience of MAPPO are what push past it, at a 20× lower decision cost than the
  rule (0.36 ms against 7 ms).
* **Tabular agents are the frugal ones.** Q-learning and SARSA survive about as often as PPO
  while spending 75-121 m/s instead of about 180 m/s. Q-learning has the highest burn precision
  (0.95) but the lowest recall (0.47): it burns rarely and only when sure. The deep agents burn
  more often (precision about 0.55) and buy their survival with fuel.
* **Value-based deep RL (DQN) and SAC are weakest** at 52 %. Resuming RPPO, DQN and SAC for
  1.2 M, 1 M and 0.3 M more steps did not beat their earlier best evaluations (the best model is
  kept), so their plateau is real, not a short budget.
* **Recurrent PPO** is no better than PPO here: the Kalman tracker already carries the memory
  the LSTM would provide, and it costs 2.4× the decision time.
* **Fuel versus urgency** (`fuel_vs_urgency.png`): Q-learning, SARSA, DQN and the rule burn
  harder as the needed Δv = (safe distance − miss) / time left rises to about 1-2 m/s. PPO, A2C,
  Recurrent PPO and MAPPO burn hardest while the need is still small: they act as soon as a
  threat is confirmed, which is the cheapest moment to dodge.
* **Right of way** turns every crossing of non-steering satellites into a safe pass (18 of 18
  collide without it, 0 of 18 with it) for about 7 m/s per satellite per crossing including the
  return to its slot. Trained agents already steer around teammates they see as tracks, so the
  rule never had to fire for MAPPO: the on and off rows are identical. It is a safety net.
* **Shared sensing** lowers collisions slightly (3.42 against 3.58 per satellite-hour) and
  **MAPPO beats independent PPO** in the fleet as well (3.42 against 3.74).
* **Explainability**: the rule surrogate reproduces Q-learning well (R² 0.87) and the deep agents
  poorly (R² 0.02-0.25), so for them the SHAP split and the what-if table are the useful
  explanations.

Plots: `comparison.png`, `cost.png`, `learning_curves.png`, `fuel_vs_urgency.png`,
`shap_importance.png`, `fleet_experiments.png` in `results/fleet/`.
<!-- /RESULTS -->

---

## 9. The program

`python app.py` (or `ORBIT-RL.exe`) opens a 1740 × 880 window (fleet panel + 3-D view) and runs at its 32 fps cap with every agent flying.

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

The panel on the left has three parts.

* **Fleet rows**: each satellite's fuel, dodges, hits and status (coasting, burning, or its
  right-of-way role).
* **"Why … did that" card** for the followed satellite:
  * the burn it made (size, grams of fuel, direction);
  * four short facts: *Threat* (distance, when it passes, how close), *Needed* (the burn the
    urgency calls for), *Choice* (how the agent's burn compares with the cheapest safe one) and,
    at a crossing, *Crossing* (who speeds up and who slows down);
  * the what-if table, the top SHAP bars and the decision-tree rule it follows.
* **Mission log**: one sentence per event for the whole fleet, covering every dodge, crossing,
  right-of-way decision and collision.

Slow motion (3×) appears only when a hit can no longer be avoided. The visual tokens (colours,
type, layout) are in DESIGN.md.

---

## 10. Testing

```
python -m pytest tests -q                            # main suite (+ tests/test_fleet.py)
cd orbit_rl_member3_repo_branch && python -m pytest tests -q   # Member 3's suite
```

`tests/test_fleet.py` checks the following:
* the orbits are separate planes at 500 km;
* an unprotected crossing ends in a collision;
* right of way gives opposite roles and avoids the collision;
* teammates appear as tracked objects;
* every exported policy runs and its SHAP values add up;
* the urgency estimate grows as the object gets closer.

## 11. Limits

* Relative motion is linearised (Clohessy-Wiltshire) around each satellite's own reference orbit.
  Satellite-to-satellite crossings use the exact circular orbits. J2 and drag are not modelled.
* Radar returns, sizes and speeds are realistic in scale but not calibrated to a real sensor.
* Right of way is a fixed protocol layered on the learned policies. MAPPO learns to cooperate
  through its team reward, but the protocol decides who speeds up.
