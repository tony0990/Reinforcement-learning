# ORBIT-RL — Member 3: Reward, Rule-Based Baseline, Evaluation Suite

> Integration update, 12 December 2026: the current real-environment factory uses Member2Env, the real collision predictor and full tracker covariance. The older study descriptions and result tables below are historical and are not rerun results. Current evidence is in results/member2/submission_study/ and REPORT_member2.md. See docs/member2_member3_integration.md.

**Status (integrated with Member 1's `OrbitEnv`, repo main @ `4a0810c`).** Reward, rule-based baseline and evaluation
suite run on the real environment (see "Run on OrbitEnv"). Still pending from teammates: Member 2's collision-probability
utility (the baseline uses my labelled stand-in `FallbackPredictor`), Member 2's tracker covariance (placeholder sigma = 5 m),
and Members 4/5's checkpoints (PPO / RecurrentPPO / SAC / DQN are reported as *unavailable*).
`orbit_mock/` is a stand-in env used for fast unit tests and for the first reward-ablation (`results/member3/mock_*`).

## Run on OrbitEnv (from the repo root)
```bash
pip install -r requirements.txt -r requirements_member3.txt
python -m pytest -q tests/member3                      # 68 passed (58 unit/mock + 10 OrbitEnv integration)
python -m experiments.run_orbit_env_eval --episodes 200 --out results/member3/orbit_eval \
       [--config configs/attack.yaml] [--ppo ckpt] [--recurrent_ppo ckpt] [--sac ckpt] [--dqn ckpt]
python -m experiments.ablation_orbit_env train --variant full --seed 0 --iters 60   # one run is ~1.5-4 min
python -m experiments.ablation_orbit_env report
```
Plug the reward into training: `OrbitEnv(cfg, reward_fn=OrbitReward(RewardConfig.for_orbit_env(env.cfg)))`
(or `make_reward_for_env(env.cfg)`).  OrbitEnv-specific facts handled (verified in `env/orbit_env.py`):
`state = {sat, fuel, t, tracks}`; `info['pulses']` is a **cumulative** count (so the reward charges `action[3] > 0` instead);
`min_miss` is the *realised* swept miss of the step; the only termination is collision, truncation at `max_steps`.
`eval/orbit_env_probe.py` wraps the env (no changes to Member 1's code) to add: per-episode `threats_spawned_total`,
per-threat realised `miss_events`, ground-truth `truth_min_miss_coast`, per-step `pulses`, and `reward_components`.

## Notes for Member 1 (found while integrating; no changes made to env/)
1. `info['pulses']` is cumulative while other info fields are per-step; `generator._next_id` is not reset between episodes.
2. Threats are aimed with a constant-velocity extrapolation of the satellite, so an agent that keeps changing its velocity
   dodges *without sensing*: my ES stand-in policy got 83% survival with 0 pulses by burning ~205 m/s per episode (≈ the whole
   ~206 m/s fuel budget). The env does not end an episode on empty fuel. Worth deciding whether this is intended.
3. The evaluator needs per-episode threat counts and per-threat miss distances; the probe computes them externally, but
   exposing them in `info` would be cleaner.

## Layout
| Path | Content |
|---|---|
| `rewards/` | `RewardConfig`, six component functions, `OrbitReward` (contract: `reward(prev, action, state, info) -> float`), ablation variants |
| `baselines/rule_based.py` | `ThresholdPolicy` (decide), `ManeuverSelector` (choose burn), `RuleBasedAgent`; thresholds 1e-4 / 1e-5 |
| `baselines/collision_interface.py` | `CollisionPredictor` protocol + `CallablePredictorAdapter` for Member 2; `FallbackPredictor` (temporary stand-in) |
| `eval/` | metrics, agent adapters (Random, Never, Rule-based, SB3 PPO/RecurrentPPO/SAC/DQN), runner, plots, export, CLI |
| `experiments/` | `common.py` (env wiring), `es_trainer.py` (stand-in learner), `ablation.py` |
| `orbit_mock/` | stand-in environment following the contract |
| `configs/reward_default.yaml` | reward weights (mergeable under `reward:` in Member 1's YAML) |
| `tests/` | 58 tests (reward, rule-based, evaluation, integration) |
| `results/eval`, `results/ablation` | generated CSV / JSON / Markdown tables / PNG plots |
| `REPORT.md` | technical report section |

## Run
```bash
pip install -r requirements.txt
python -m pytest -q                                   # 58 passed on the delivered code
python -m eval.run_evaluation --episodes 200 --out results/eval \
       --extra-npy results/ablation/models/full_s1.npy   # + --ppo/--recurrent_ppo/--sac/--dqn <checkpoint>
for v in full no_fuel no_close_approach no_station_keeping no_sensing; do for s in 0 1 2; do
  python -m experiments.ablation train --variant $v --seed $s --iters 70; done; done   # ~2 min per run
python -m experiments.ablation report
```
Missing checkpoints are reported as `unavailable` (never fabricated).

## Integration checklist (what to verify against the real repo)
1. **Env factory** — `experiments/common.make_env_factory`: build `OrbitEnv` with `reward_fn=make_reward(cfg)` (or call it in `step`).
2. **State/info keys** — `RewardConfig.*_key` fields (`pos`, `dv`, `min_miss`, `collision`, `pulses`, ...) map to Member 1's names. Extra keys the evaluator uses:
   `threats_spawned_total` (needed for collisions/1000 threats), `miss_events` (per-threat realised miss), `truth_min_miss_coast` (ground-truth risk, for the unnecessary-manoeuvre criterion; fallback: previous `min_miss`), `terminated`/`truncated`.
   **If the real env lacks these, ask Member 1 to expose them** — the metrics cannot be computed honestly otherwise.
3. **Observation parser + action layout** — `experiments/common.parse_picture` and `RuleBasedAgent(to_action=...)`; the mock uses `[thrust_xyz in [-1,1]*dv_max, pulse>0]`.
4. **Member 2 predictor** — wrap with `CallablePredictorAdapter(fn, call=lambda f,p,v,s: f(...))` and pass as `predictor=`. Do not report results with `FallbackPredictor` as Member 2's Pc.
5. **Units** — rewards assume metres, m/s; change `d_hard`, `d_safe`, `station_sigma`, `dv_ref` if the env uses km.

## Metric definitions (eval/metrics.py)
Survival = fraction of episodes reaching the horizon without collision (early end without collision, e.g. slot lost, counts as not completed) ·
Collisions/1000 threats = 1000·Σcollisions/Σthreats · Total Δv = Σdv · Miss distance = realised closest approach per threat · Unnecessary rate = unnecessary burns / burns, where a burn (dv>1e-3 m/s) is justified iff the ground-truth coasting miss before the burn was < `risk_miss` = 100 m (arbitrary, configurable; recovery burns count as unnecessary under this strict definition) · Pulses = total and per episode.

## Known limitations
Mock environment (straight-line threats, simplified sensor); stand-in ES learner instead of PPO; reward weights tuned only on the mock; rule-based baseline coarsely tuned (station-keeping deadbands on 30 separate seeds, before final environment changes were frozen).
