# Optional Member 2 sensing improvement

This addendum is separate from the original submission study. The original
10 J / two-step settings remain the CLI defaults; original report and slides
describe that baseline. This study adds an optional, stronger simulated sensor.

## Method

Seven profiles were compared on development seeds 1100–1105 in both default
and attack scenarios (84 episodes). The 160 J every-step profile was selected
and frozen in selection_before_test.json before testing on seeds 200000–200019
(20 episodes per profile per scenario, 80 held-out episodes). No retuning on
test results was performed. The same seed lists, physics, noise, shield,
fuel budget and threat configuration were used for both test profiles.

The powered_sensor helper scales reference_range by (E/E_base)**0.25. In the
existing inverse-fourth-power signal model this multiplies signal strength
linearly with pulse energy. Detection is still probabilistic. This declares
an additional model assumption; it is not hardware calibration or a free
software improvement. Coverage and measurement noise are unchanged.

## Held-out results

| Scenario | Profile | Completed | 95% survival interval | Mean duration (s) | Mean delta-v (m/s) | Energy per live second (J) | Largest position offset (m) |
|---|---|---|---|---|---|---|---|
| default | baseline | 12/20 (60%) | 38.7–78.1% | 500.1 | 18.5 | 5.00 | 4777.9 |
| default | power_160J | 20/20 (100%) | 83.9–100.0% | 600.0 | 18.6 | 160.00 | 3900.3 |
| attack | baseline | 0/20 (0%) | 0.0–16.1% | 85.2 | 13.2 | 5.04 | 2037.4 |
| attack | power_160J | 15/20 (75%) | 53.1–88.8% | 528.4 | 86.5 | 160.00 | 12145.3 |

The stronger profile uses 160 J every second rather than 10 J every two
seconds: 32 times as much sensor energy per simulated second. A full 600-second
episode consumes 96 kJ versus 3 kJ. This simulator records energy and penalises
it in the reward, but has no battery capacity, thermal or radar duty-cycle
constraints. Hardware feasibility therefore remains unverified.

The profile was selected for episode completion, rather than for maximising
the weighted reward. Mean reward returns are included in the CSV; survival
and the weighted reward need not improve together.
In attack, the stronger profile's mean return was -120.94 versus -106.00
for baseline, reflecting substantial energy, fuel and displacement costs.
All five remaining attack collisions involved already tracked objects;
two occurred after exhausting the available approximately 205.6 m/s delta-v.

Early collision stops cost accumulation; smaller episode totals do not imply
greater efficiency. The position-offset column also matters: a controller can
survive while drifting far from its target orbit. Survival is a sampled
simulation result, not a safety guarantee, and 20 episodes leave wide intervals.
The threat generator targets extrapolated current satellite motion, so equal
random seeds preserve the stochastic schedule but do not produce identical
encounter geometry after policies move differently. Results are specific to
this simulator and these configurations.

## Other profiles and next steps

Scanning every second at 10 J still completed zero of the six development
attack episodes, although it extended mean survival time. The experimental
periodic preventive controller completed zero of six attack episodes at all
three power settings and consumed substantial delta-v; it was not selected.
See development_comparison.csv for all results.

The next software study should target multi-threat manoeuvre planning and
explicit station keeping, with fuel/energy budgets included in policy selection.
Members 1/2 should agree on calibrated sensing and actuator assumptions, and
Members 3/4/5 should use the same frozen profiles for reward, training and
evaluation. Increasing radar capability cannot resolve every physically
unavoidable late or simultaneous encounter.

## Run

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m member2 --config configs/attack.yaml --steps 600 --pulse-period 1 --pulse-energy 160 --render
.\.venv\Scripts\python.exe -m validation.improve_member2 --stage test --profiles baseline power_160J
.\.venv\Scripts\python.exe -m pytest tests orbit_rl_member3_repo_branch/tests/member3 -q
```

124 tests passed with five expected robustness warnings. The CLI smoke checks
charged 640 J for four 160 J pulses and 20 J for two default 10 J pulses.
Raw episode records, aggregate metrics and configurations are retained.
