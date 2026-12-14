# Member 2: sensing, tracking and safety

This is the local Member 2 submission implementation. `Member2Env` uses Member 1's existing
physics, action space and observation space. Existing `OrbitEnv` users keep
their current setup. Member 3's baseline and evaluation sources are integrated
with the real predictor, full covariance, energy accounting and a policy-info boundary.

## Start here

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_member2.txt
.\.venv\Scripts\python.exe -m pytest tests/test_member2.py -q
.\.venv\Scripts\python.exe -m member2 --steps 60 --seed 0
```

For a window, add `--render`. Use `--no-shield` for an unshielded diagnostic
run. The example policy coasts and pulses every other step; it is not an RL
agent. A successful episode does not establish a survival-rate benchmark.

### VS Code and Code Runner

Open the repository folder in VS Code (`code .` from the repository root),
then open `member2.py`. The workspace settings in `.vscode/settings.json`
select `.venv/Scripts/python.exe` and make Code Runner use that interpreter
with the repository root as its working directory. Create/install the venv
with the commands above before running. Opening the file alone does not load
these workspace settings.

Code Runner explicitly passes `$fullFileName` when using its custom Python
executor. For `member2.py` only, its Run Code button adds `--render --steps 300`
to open the simulation window. Other Python files keep their own arguments.
The window closes when the episode ends; press Run Code again to replay.

On this machine, the global Python 3.10.0 installation has Gymnasium 1.4.0,
which raises a `typing.Generic` error during import. The project environment
uses the already-required Gymnasium 0.29.1; the global installation is separate.

For the Member 1 handoff and acceptance checklist, see
[`docs/member1_member2_integration.md`](docs/member1_member2_integration.md).
Run `python -m validation.member1_member2` for smoke checks across the three
existing scenario configurations.

## Modules and units

| File | Responsibility |
|---|---|
| `sensing/sensor.py` | Pulse detection, range/cone limits, Gaussian measurement noise, energy accounting |
| `tracking/kalman.py` | Six-state constant-velocity Kalman filter, covariance, outlier rejection, track ageing |
| `safety/collision.py` | Signed TCA, miss distance and numerical Gaussian encounter-plane collision probability |
| `safety/shield.py` | Check proposed action, search alternative burns, report unresolved risk |
| `member2.py` | Opt-in integration, episode resets, metadata, command-line demonstration |
| `tests/test_member2.py` | Numerical, behavioural and environment integration checks |

Coordinates are absolute Hill/LVLH positions in metres and velocities in m/s,
as required by `env/interfaces.py`. Covariance ordering is
`[x, y, z, vx, vy, vz]`; its blocks have units m^2, m^2/s and m^2/s^2.
Collision prediction takes relative position and relative velocity.

## Sensor

The signal model is `S = S_ref * (radius/radius_ref)^2 * (range_ref/range)^4`;
`Pd = 1 - exp(-S)`. `S_ref` is chosen to reproduce `reference_probability`.
Defaults are illustrative: 800 km maximum range, 360-degree coverage,
90% detection for a 1 cm radius object at 200 km, 5 m position noise,
0.1 m/s velocity noise and 10 J per pulse. This is an inverse-fourth-power
simulation model, not a calibrated radar equation or hardware specification.
The boresight is a configurable fixed direction in the Hill frame; an attitude
model is outside the current environment interface.

`scan(sat, threats, rng)` is called only when the executed pulse command is
positive. It spends energy even if no object is detected. Standalone sensors
use the supplied RNG unless constructed with an independent `rng=`. In
`Member2Env`, the sensor uses an independent stream derived from the explicit
episode seed, so pulse schedules do not consume threat-generation randomness.
No true threat positions are supplied to the tracker or shield.

## Tracker

`update(detections)` runs once per environment step. Between measurements it
propagates state and uncertainty; during a measurement it performs a Kalman
correction with a Joseph covariance update. After 30 steps without an accepted
measurement the track expires. The simulator supplies object IDs; this first
version assumes correct association and has no false detections.

Noise settings are matched to the sensor automatically by `Member2Env` unless
an explicit `TrackerConfig` is supplied. The step duration must match the
environment. No-pulse and empty-pulse updates both perform prediction and age
tracks; distinguishing missed scans would require a new Member 1 interface.

## Collision predictor and shield

`CollisionPredictor.assess(rel_pos, rel_vel, sigma_pos=5, covariance=None)`
returns `tca`, `miss_distance`, `collision_probability`, and an `is_valid()`
method. Negative TCA means the nominal closest approach is in the past; Pc is
zero for past encounters or encounters beyond the configured 60 s horizon.
Zero relative velocity raises `ValueError`: the short-encounter plane model
does not apply. The shield treats unsupported predictions as unresolved risk.

With a 6x6 covariance, `[I, tI]` propagates uncertainty to TCA, including
position/velocity cross terms. The covariance and miss vector are projected
onto a plane normal to relative velocity. A deterministic numerical integral
computes the Gaussian mass inside a disk of combined hard-body radius.
The implementation uses a 1e-12 variance floor for singular covariance inputs.
Without covariance, scalar position and velocity uncertainties are assumed.

This follows the short-encounter Gaussian model described in the
[NASA conjunction assessment material](https://www.nasa.gov/cara/step-2-close-approach-risk-assessment/).
Assumptions include linear relative motion, Gaussian errors and an exactly
known satellite state. The integration radius defaults to the satellite's
configured radius plus a conservative 0.5 m debris radius. It is a configured
size bound, not a claim that the sensor measured object size.

The shield evaluates the delivered burn (including fuel limits), preserves
the pulse command, checks all estimated tracks and searches coasting plus
three burn levels along 26 directions. A predicted mean hard-body overlap is
unsafe even when a large covariance dilutes Pc. It preserves a safe proposal,
otherwise chooses the cheapest tested safe burn or a lower-risk best effort.
It reports `safe`, `overridden_safe`, `best_effort`, `unresolved`, or `no_fuel`.
Finite action search, straight-line prediction, stale tracks and unseen threats
mean this is not a guarantee against every collision. It makes its decision
before the current step's pulse, matching Member 1's step ordering.

The integrated shield also checks each nominal candidate trajectory using
Member 1's CW propagation and swept segments. This catches nominal CW
collisions missed by the linear approximation. It uses estimated tracks.
Standalone shield callers must pass `orbital_mean_motion` and `dt` for this guard.

## Integration and Member 3 handoff

```python
from member2 import Member2Env

env = Member2Env("configs/easy.yaml", reward_fn=member3_reward)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)
```

Use an actual Member 3 reward callable in place of `member3_reward`.
All stateful Member 2 modules reset at episode boundaries. Metadata includes:

- `pulse_energy_j`: energy for this step (zero without a pulse).
- `sensor_energy_j`: cumulative pulse energy for this episode.
- `track_estimates`: dictionaries containing `id`, `pos`, `vel`, `cov`,
  nearest first and limited to the same slots as the observation.
- `shield_status`, `shield_interventions`, `shield_risk_before`, `shield_risk_after`.

Observations retain their original size. Covariance is available in metadata,
not inserted into the RL observation. Member 3's info-aware parser now consumes
the full covariance. The 5 m scalar assumption remains only as a compatibility
fallback when no metadata is supplied. Existing historical result tables are unchanged.

For the existing scalar-sigma baseline interface:

```python
from safety import CollisionPredictor

predictor = CollisionPredictor(hard_body_radius=5.5)
# Pass predictor= to Member 3's rule_based_factory/make_rule_based.
# Or use its existing adapter:
adapter = CallablePredictorAdapter(predictor.as_dict)
```

`CallablePredictorAdapter` is provided by Member 3's
`baselines/collision_interface.py`. For a full covariance-aware caller:

```python
assessment = predictor.assess(
    track.pos - sat[:3], track.vel - sat[3:], covariance=track.cov
)
```

Member 3's real-environment factory now uses `Member2Env` by default and keeps
the shield disabled unless explicitly requested. Its baseline uses the real
`CollisionPredictor` and forwards the full covariance for assessment and burn
selection. Evaluation ground truth stays outside policy inputs. The reward
charges `pulse_energy_j` at 0.0005 reward/J, preserving 0.005 for a 10 J pulse.
Use `use_member2=False` on the factory to reproduce the original environment.
See `docs/member2_member3_integration.md` for details.

## Validation and next team decisions

```powershell
.\.venv\Scripts\python.exe -m validation.member2 --output results/member2
```

This produces sensor calibration, tracker-error and intervention plots plus
`summary.json` for deterministic synthetic checks. These are module validation
results, not a final all-agent evaluation or a fully calibrated physical model.

Checked locally: 128 tests pass across `tests/` and Member 3's tests, including
full-covariance integration, policy-input isolation and one miss event per threat.
In the seeded tracking trial, position RMSE after warm-up fell from 8.13 m for
raw measurements to 1.40 m for filtered estimates. In the single-object
integration trial, coasting collided; the shield used one 0.707 m/s burn and
achieved a 6.34 m minimum swept separation (true hard-body radius 5.3 m).
These numbers describe those synthetic trials only.

Before final training, agree with Member 1 on boresight/attitude, lifecycle and
whether covariance should enter observations; with Member 3 on prediction
inputs, thresholds and reward accounting; and with Members 4/5 on fixed sensor
and shield settings so training and evaluation use the same setup.
Unmodified `OrbitEnv` shares one RNG between sensing and threat generation.
`Member2Env` resolves that coupling for its sensor through an independent
stream. Motion-dependent spawning still aims objects at the satellite's
current predicted position; agree on fixed scenario definitions for final
cross-agent comparisons.

## Submission study

```powershell
.\.venv\Scripts\python.exe -m pytest tests orbit_rl_member3_repo_branch/tests/member3 -q
.\.venv\Scripts\python.exe experiments_member2.py --episodes 20 --tuning-episodes 8 --out results/member2/submission_study
.\.venv\Scripts\python.exe -m validation.study_plots
```

The cadence study uses development seeds 1000–1007 and selects a two-second
pulse interval. The held-out study uses seeds 100000–100019 across 18 cases,
for 360 test episodes. `submission_study/` contains the final corrected runs.
`final_study/` is an earlier exploratory run and is not the submission evidence.
The shield completes 100%, 50% and 0% of the easy/default/attack test episodes.
The perfect-detection oracle completes 100%, 100% and 55%. These are simulation
results with 20 episodes per case, not a guarantee of safety. Reported cost
totals stop at collision and must not be ranked as efficiency without matching exposure.
The `member2.py` CLI uses Member 3's real reward by default; add
`--reward placeholder` only to reproduce the original diagnostic reward.

## Controlled recording

```powershell
.\.venv\Scripts\python.exe -m validation.record_member2
```

`results/member2/known_encounter.gif` records one known approaching object,
with guaranteed detection and low measurement noise. It illustrates one
shield intervention using Member 1's renderer. It is not an attack-scenario
benchmark. The full study uses the declared probabilistic sensor settings.

## Independent logic audit

Run `.\.venv\Scripts\python.exe -m validation.audit_logic` for a 300,000-sample
probability cross-check, a CW-versus-linear counterexample, known safe/unsafe
encounters and traced late/unseen detections. The audit also corrected the
station-keeping reward to use position only, excluding the velocity part of
the six-state satellite vector from a distance measured in metres.

## Optional sensing improvement study

**Reward objective update:** the stronger sensor's higher completion rate is
not an overall reward improvement. A later matched-seed reward study selected
an adaptive 10/80 J schedule on development runs, then rejected it as a general
improvement after attack test reward worsened. Defaults remain unchanged.
See `docs/member2_reward_review.txt` and `results/member2/reward_optimization/`.
The slot controller and `EfficientShield` are experimental, unselected candidates.

The original settings and submission results above remain the baseline.
The CLI also accepts `--pulse-period` and `--pulse-energy`. For example:

```powershell
.\.venv\Scripts\python.exe -m member2 --config configs/attack.yaml --steps 600 --pulse-period 1 --pulse-energy 160 --render
```

This optional profile changes the **simulated sensor capability**, using 160 J
per pulse instead of 10 J and one pulse per second instead of every two seconds.
It costs 32 times as much sensor energy per simulated second. It does not
guarantee detection and has not been calibrated against physical radar hardware.
Measurement noise, maximum range, threat scenarios, fuel and actuator limits
stay the same. CLI defaults remain 10 J every two steps.

`sensing/profiles.py` scales the existing inverse-fourth-power signal model
linearly with pulse energy. `validation/improve_member2.py` compares seven
profiles on separate development seeds, then evaluates the selected profile
against the baseline on fresh seeds. The selection is recorded before the test
in `results/member2/improvements/selection_before_test.json`.

The optional `safety/preventive.py` controller is an experimental comparison:
bounded periodic motion did not complete any of the six development attack
episodes and used substantial fuel. It is not the recommended CLI policy.

```powershell
.\.venv\Scripts\python.exe -m validation.improve_member2 --stage development
.\.venv\Scripts\python.exe -m validation.improve_member2 --stage test --profiles baseline power_160J
```

Results, raw episode records and exact configurations are in
`results/member2/improvements/`. Interpret survival together with duration,
energy, delta-v and orbital displacement: collisions stop cost accumulation,
and motion-dependent threat targeting limits generalisation beyond this simulator.

On the 20 fresh test seeds per scenario, baseline versus stronger-sensor
completion was 12/20 versus 20/20 in default, and 0/20 versus 15/20 in attack.
The stronger attack profile used mean delta-v 86.5 m/s and reached a maximum
position offset of 12.1 km across the runs. It also had a worse mean weighted
reward in attack despite better survival. This is a survival improvement with
material costs, rather than an overall optimum. See `docs/member2_improvements.md`
for intervals, exact settings and limitations.
