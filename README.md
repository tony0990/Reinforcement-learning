# ORBIT-RL

> **The final, complete project is in [`final RL/`](final%20RL/)**: the multi-agent fleet, all eight trained agents, XAI, evaluation, the app and the presentation. Start with [`final RL/PROJECT_WORKFLOW.md`](final%20RL/PROJECT_WORKFLOW.md) and [`final RL/RUN_GUIDE.md`](final%20RL/RUN_GUIDE.md).


Satellite collision avoidance as a Gymnasium environment. This is Member 1's platform:
simulation core, threats, rendering and the interface contract everyone else plugs into.

```
pip install -r requirements.txt
python demo.py                    # fly it yourself: arrows / W,S burn, Space pulse, N day/night, C view, R reset
python demo.py --agent random     # random baseline
python demo.py --agent idle       # never-manoeuvre baseline
python demo.py --config configs/attack.yaml   # meteoroid attack: most objects aim straight at you
python -m tests.test_core         # run from the project folder
```

## Layout

| Folder | What is in it |
|---|---|
| `env/` | `OrbitEnv`, Clohessy-Wiltshire dynamics, Tsiolkovsky fuel, the interface contract and its stubs |
| `threats/` | Debris and meteoroid generator (speeds, sizes, meteor showers) |
| `render/` | pygame renderer: Hill-frame view, Earth view, HUD |
| `configs/` | `default.yaml`, plus `easy.yaml` and `attack.yaml`, which only list overrides |

## Using the environment

```python
from env.orbit_env import OrbitEnv

env = OrbitEnv("configs/easy.yaml", render_mode="human")   # or "rgb_array" for frames
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

- **Frame**: Hill/LVLH, x radial, y along-track, z cross-track, in metres and m/s.
- **Action** `Box(-1, 1, (4,))`: Δv on x/y/z, scaled by `max_dv_per_step`. A pulse fires when `action[3] > 0`.
- **Observation**: satellite state (position in km, velocity in m/s), fuel fraction, then
  `threat_slots` × [position relative to the satellite divided by sensor range, relative velocity in km/s, valid flag], nearest first.
  Only tracked threats appear, so the agent sees threats only after a pulse.
- **Info**: `dv`, `fuel_left`, `min_miss`, `collision`, `pulses`.
- An episode ends on a collision (`terminated`) or after `max_steps` (`truncated`).

## Plugging in your module

Pass it to the constructor. Its signature must match `env/interfaces.py`:

```python
OrbitEnv(cfg, sensor=MySensor(), tracker=MyTracker(), shield=MyShield(), reward_fn=my_reward)
```

| Interface | Signature | Owner |
|---|---|---|
| Threat generator | `spawn(t, rng, sat=None) -> list[Threat]` | M1 |
| Sensor | `scan(sat, threats, rng) -> list[Detection]` | M2 |
| Tracker | `update(detections) -> list[Track]` | M2 |
| Safety shield | `filter(state, action) -> action` | M2 |
| Reward | `reward(prev, action, state, info) -> float` | M3 |

`state` and `prev` are dicts with the keys `sat`, `fuel`, `t` and `tracks`.

## Threats

Every object is aimed at where the satellite will be `warning_time_s` seconds later (10 s by
default) and spawns that far out (speed × warning time), so a 72 km/s meteoroid gives the same
reaction time as 7 km/s debris. Because threats follow the satellite, not the orbit's origin,
drifting away does not make you safe: you have to dodge. Two kinds of object come in:

- **Attackers**, the `attack_fraction` share, are on a direct collision course (miss under `attack_miss_m`).
  A short burn of 2 to 3 m/s moves the satellite out of the way; the tests check this.
- **The rest** pass at a Gaussian miss distance (`miss_sigma_m`): near-misses an agent should learn to ignore.

`Threat.attack` records which kind each object is. It is ground truth for evaluation, so don't put it in an agent's observation.
The sensor range (800 km) covers the farthest spawn, so one pulse can see every object.
`configs/attack.yaml` is the hard mode: 80% meteoroids, 60% attackers and frequent meteor showers.

## Reading the screen

- **Main view**: a chase camera behind the satellite, with Earth below. Everything runs at normal
  speed, near misses included, so you can always react. Only when a hit is certain (not even a
  full burn in any direction could get the satellite clear in time) does the picture go into 8×
  slow motion and cut to a camera looking past the satellite at the incoming object.
  Key taps made while a step is being drawn still count on the next step. Fast objects leave glowing trails.
  Press **C** or click the view button to cycle the camera: Chase, Top down, Front, Behind, Side, Below.
  Press **N** or click the button at the top left to switch between day and night. At night the
  satellite sits in Earth's shadow with city lights below, and its wingtip lights blink.
  Earth uses 8k maps under the satellite and softer versions toward the horizon. Earth uses real day, night and
  cloud maps, with city lights on the night side, sun glint on the oceans, and an atmosphere glow on the
  horizon. Earth turns 4× faster than simulation time so the motion is easy to see.
  The satellite is a gold-foil bus with solar wings, a dish facing Earth, and a thruster on every face.
  A burn fires the nozzles opposite the Δv, and you see the exhaust jet.
  Distances to threats are squeezed on a log scale beyond 15 m, so a debris object 50 km away is
  visible and still arrives exactly when the simulation says it does. A tracked object gets cyan
  brackets, its distance, and a dotted predicted path. If it is off screen, an arrow on the screen
  edge points at it. A hit blows the satellite apart.
- **Radar (bottom left)**: the Hill frame on log range rings, with the safety ellipsoid, velocity
  ticks, and the next closest approach. A filled dot is tracked; a hollow grey one has not been detected.
- **Orbit (top right)**: Earth with the orbit, the satellite and a decorative LEO debris field, at 60× time.
- **HUD (bottom)**: fuel, Δv used, reward, last action, threat counts. A collision-risk banner
  appears when a tracked pass would cross the safety volume.

In `human` mode each step is drawn as 8 frames at 32 fps, so you can watch threats arrive.
`rgb_array` returns one 1280×720 frame per step and needs no window, so it works for training and recording.

## Credits

Earth day, night and cloud maps: [Solar System Scope](https://www.solarsystemscope.com/textures/),
CC BY 4.0, based on NASA imagery. They live in `render/assets/`.

## Not built yet

MP4/GIF recording and replay, optional J2 and drag, and the PPO smoke test.
