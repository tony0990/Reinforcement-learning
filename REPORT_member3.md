# Member 3 — Reward, Rule-Based Baseline and Evaluation (technical report section)

> Integration update, 12 December 2026: the current real-environment factory uses Member2Env, the real collision predictor and full tracker covariance. The older study descriptions and result tables below are historical and are not rerun results. Current evidence is in results/member2/submission_study/ and REPORT_member2.md. See docs/member2_member3_integration.md.

> **Status:** sections 1-7 below report the first study on my mock environment. Section 8 reports the integration with Member 1's real `OrbitEnv`. Still pending: Member 2's collision-probability utility (baseline uses a stand-in Pc), tracker covariance, and Members 4/5's checkpoints.

> **Scope warning.** All experimental numbers below come from the *mock* environment (`orbit_mock`) because the team
> repository was unavailable. Treat them as validation of the pipeline and as provisional reward-design evidence, not as ORBIT-RL results.
> "Expected" or "intended" statements are marked as such.

## 1. Reward design
Per-step reward r = r_surv + r_fuel + r_col + r_close + r_sk + r_pulse (all in `rewards/components.py`):

* **Survival**: +w_s per step alive; +w_T once when the horizon is reached; −w_e once on early non-collision termination (no bonus). The terminal bonus cannot be farmed.
* **Fuel**: r_fuel = −w_f·Δv/Δv_ref − w_m·1[Δv>ε].
* **Collision**: r_col = −w_c·1[collision] (episode ends, paid once).
* **Close approach**: u = clip((d_safe−d)/(d_safe−d_hard), 0, 1); r_close = −w_close·u^p. Bounded (no 1/d singularity), continuous, zero beyond d_safe; inf/NaN miss → 0.
* **Station keeping**: r_sk = w_sk·exp(−(|r|/σ)²)·1[d ≥ d_safe]; the gate removes the reward while a threat is inside d_safe so it never rewards holding position against an avoidance need.
* **Sensing**: r_pulse = −w_p·pulses·energy.
Inputs are sanitised (NaN/inf/None → neutral value); the sum is clipped to ±1000; components are exposed in `last_components`.

## 2. Weights and tuning
Final defaults: w_s=0.05, w_T=10, w_c=100, w_e=100, w_f=0.2 (Δv_ref=0.1 m/s), w_m=0.02, w_close=0.5 (d_hard=15 m, d_safe=150 m, p=2), w_sk=0.3 (σ=100 m), w_p=0.02.
Scale logic: per-step terms ≲ 1; one-off terms (collision, early termination) dominate so that failing is always worse than any accumulated per-step cost.
**Findings from tuning on the mock (actual, informal):** (i) with w_e=20 and w_close=0.5/d_safe=300, accumulated close-approach penalty (≈−60/episode in dense traffic) exceeded the early-termination penalty, so *ending the episode early was optimal* — w_e was raised to 100 and d_safe lowered; (ii) with a small w_sk (0.05) leaving the slot dominated holding it; (iii) the terminal bonus was initially also paid on early termination (a bug, fixed). **Strategy for the real env:** run the full agent with each weight ×{0.3, 1, 3}, check that (a) a coast agent scores below a competent avoider, (b) terminating early never beats staying, (c) pulses are neither always on nor never on; adjust one weight at a time using the ablation script.
No systematic sweep was run; defaults are proposals.

## 3. Ablation methodology and findings
Five variants (full, no_fuel, no_close_approach, no_station_keeping, no_sensing); each trained with an evolution-strategies linear policy (70 iterations, 3 training seeds) under the variant reward, then evaluated on the same 100 fixed test seeds in an environment using the *full* reward. This is **not PPO**; conclusions concern this learner on this mock.

### Ablation table (mean ± std over 3 training seeds)
| variant | training_seeds | survival_% | collisions_per_1000 | dv_per_episode | unnecessary_% | maneuvers_per_ep | pulses_per_episode | median_miss_m |
|---|---|---|---|---|---|---|---|---|
| full | 3 | 91.3 ± 5.7 | 4.51 ± 3.1 | 5.04 ± 0.78 | 58.7 ± 8.6 | 190 ± 4.5 | 187 ± 8.4 | 201 ± 27 |
| no_fuel | 3 | 65 ± 56 | 0.828 ± 0.76 | 6.86 ± 1.3 | 76.8 ± 12 | 157 ± 69 | 127 ± 86 | 327 ± 1.3e+02 |
| no_close_approach | 3 | 85.7 ± 3.2 | 7.46 ± 1.8 | 2.45 ± 0.15 | 23 ± 2.4 | 188 ± 2.2 | 149 ± 67 | 108 ± 1.5 |
| no_station_keeping | 3 | 95.3 ± 2.9 | 2.35 ± 1.5 | 5.39 ± 0.33 | 63.4 ± 11 | 196 ± 2.2 | 174 ± 36 | 224 ± 44 |
| no_sensing | 3 | 96 ± 2.6 | 2.01 ± 1.3 | 5.34 ± 0.28 | 65.6 ± 5 | 196 ± 2.5 | 194 ± 4.6 | 226 ± 15 |

**Observations (actual, with caveats):**
* Removing the **fuel** penalty raised mean Δv (6.9 vs 5.0 m/s per episode, averaged over 3 seeds) — the expected direction. One of its three seeds converged to a policy that lost the slot every episode (0% survival, hence 65 ± 56%), so the survival figure for this variant is a training failure of one seed, not an effect of the term; the other two seeds had 97–98% survival and ~1 collision/1000 threats.
* Removing the **close-approach** penalty produced the clearest effect: the lowest Δv (2.45 vs 5.0), lowest unnecessary-manoeuvre rate (23% vs 59%), lowest survival (85.7 vs 91.3%) and the most collisions (7.5 vs 4.5 per 1000). Consistent across all three seeds in Δv and unnecessary rate; the collision difference is smaller than seed variation for the full variant (2.0–7.9).
* Removing **station keeping** or **sensing** did not worsen survival here (95–96% vs 91%); differences are within seed noise. Sensing cost (w_p=0.02) is not binding: all variants, including the full reward, pulse on ≈ 130–195 of ≈ 200 steps. We therefore cannot claim the sensing term teaches selective sensing; w_p probably needs to be raised (expected, untested).
* With only 3 seeds and 100 test episodes, differences of a few survival points are not significant. "Maneuvers per episode" ≈ 190 means these policies apply tiny burns almost every step, so their high "unnecessary" rate partly reflects continuous trimming.

## 4. Rule-based baseline
`ThresholdPolicy` triggers when the largest valid Pc over tracked threats exceeds 1e-4 (industry) or 1e-5 (conservative). `ManeuverSelector` tries 26 deterministic directions × Δv levels {0.05, 0.1, 0.2, 0.5} m/s in ascending cost and returns the cheapest burn that brings the Pc of **every** track below 0.1×threshold; otherwise the best-effort burn, or none if nothing improves. Burn effect on relative velocity: v_rel − Δv. Pulses on a fixed period (5 steps). When no avoidance burn is needed a PD-style slot-restoring burn is used (deadbands tuned coarsely on 30 non-test seeds). Deterministic. Pc comes from `FallbackPredictor` (encounter-plane Gaussian, constant-density approximation) **because Member 2's utility was not available** — swap via `CallablePredictorAdapter`. Limitations: straight-line encounter model, fixed sensing schedule, unseen threats cannot trigger burns, no fuel-optimal return.

## 5. Evaluation protocol
200 fixed test seeds (100000–100199, disjoint from training seeds ≥1000·… and tuning seeds 5000–5029); scenarios are pre-generated from the seed independent of the agent; a fresh evaluation env per agent; adapters call inference only (`deterministic=True`); the reward in the evaluation env is always the full reward. Statistics: Wilson 95% CI (proportions), bootstrap 95% CI over episodes (ratios, means), median/percentiles for distributions. Zero denominators yield NaN, shown as n/a.

## 6. Experimental results (mock environment, 200 episodes)
| agent | status | episodes | survival_rate_% | survival_ci95_% | collisions_per_1000_threats | coll_ci95 | threats | total_dv_m/s | dv_per_ep_mean | dv_per_ep_std | miss_median_m | miss_p5_m | miss_p95_m | unnecessary_rate_% | maneuvers | pulses_total | pulses_per_ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | ok | 200 | 2.0 | [0.8, 5.0] | 1.01 | [0, 2.57] | 1978 | 8540.71 | 42.704 | 14.246 | 422.7 | 119.6 | 891.2 | 91.2 | 19626 | 9896 | 49.48 |
| never_manoeuvre | ok | 200 | 85.5 | [80.0, 89.7] | 7.8 | [5.2, 10.6] | 3717 | 0.0 | 0.0 | 0.0 | 105.5 | 32.6 | 146.3 | n/a | 0 | 0 | 0.0 |
| rule_based_industry | ok | 200 | 99.5 | [97.2, 99.9] | 0.25 | [0, 0.78] | 3956 | 3026.73 | 15.134 | 4.234 | 129.0 | 60.0 | 218.6 | 31.39 | 6419 | 7986 | 39.93 |
| rule_based_conservative | ok | 200 | 100.0 | [98.1, 100.0] | 0.0 | [0, 0] | 3960 | 3565.24 | 17.826 | 3.943 | 140.4 | 68.1 | 240.1 | 41.19 | 7670 | 8000 | 40.0 |
| ppo | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| recurrent_ppo | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| sac | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| dqn | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| es_policy_standin | ok | 200 | 96.0 | [92.3, 98.0] | 2.07 | [0.755, 3.71] | 3864 | 964.92 | 4.825 | 1.127 | 215.2 | 56.7 | 433.4 | 65.64 | 38853 | 38842 | 194.21 |

Plots: `results/eval/plots/01…07_*.png`, `results/ablation/plots/08_ablation_comparison.png`. PPO / RecurrentPPO / SAC / DQN: **unavailable** (no checkpoints). `es_policy_standin` is the ES policy from ablation seed 1 (full reward), not PPO.

Reading the table (actual): the never-manoeuvre agent collides in ~14.5% of episodes; both rule-based agents nearly eliminate collisions (0.25 and 0 per 1000 threats; 99.5% / 100% survival) but use ≈15–18 m/s Δv per episode, 3–4× the ES policy, and 31–41% of their burns are unnecessary by the criterion; the conservative threshold costs more Δv and more unnecessary burns for no survival gain visible at this sample size. The random agent almost always loses the slot (2% survival). Rule-based Δv is inflated by the recovery burns, which count as "unnecessary" under the strict definition.

**Reward-component plot (07), actual observation:** the "survival" component includes the early-termination penalty, which is why the random agent's survival bar is strongly negative. Under the full reward the rule-based agents score *lower* total return (≈ −60 per episode, mostly fuel and close-approach terms) than never-manoeuvre (≈ −55) despite almost no collisions, because their Δv cost outweighs the avoided collision penalty at these weights. This suggests w_fuel is high relative to w_collision for this mock; it should be revisited when tuning on the real environment (open design question, not resolved here).

## 7. Limitations and future work
Mock environment only; weights not tuned on OrbitEnv; stand-in learner; "unnecessary" threshold of 100 m is arbitrary (report sensitivity once real data exist); the rule-based agent's fixed sensing schedule and recovery burns are crude; no statistical test across ablation variants; add a PPO trainer to `experiments/ablation.py` (Trainer protocol) and re-run with ≥5 seeds.


## 8. Real-environment evaluation (Member 1's OrbitEnv, repo main @ 4a0810c)
Protocol: default config (dt 1 s, 600 steps, 0.05 threats/step, 25% attackers), 200 fixed test seeds (100000-100199),
reward preset `RewardConfig.for_orbit_env` (w_survival 0.05, terminal 10, collision 100, fuel 0.3 per m/s, close-approach 1.0 with
d_safe 200 m, station-keeping 0.02, pulse 0.005 per pulse; **untuned proposals**). "Unnecessary" = burn when the ground-truth coasting
miss was >= 20 m (4x hard-body radius; configurable). Rule-based: Pc from my stand-in `FallbackPredictor` with an assumed 5 m
position sigma (OrbitEnv's stub tracker has no covariance), pulse every 2 steps, station-keeping recovery on.

| agent | status | episodes | survival_rate_% | survival_ci95_% | collisions_per_1000_threats | coll_ci95 | threats | total_dv_m/s | dv_per_ep_mean | dv_per_ep_std | miss_median_m | miss_p5_m | miss_p95_m | unnecessary_rate_% | maneuvers | pulses_total | pulses_per_ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | ok | 200 | 1.0 | [0.3, 3.6] | 73.04 | [65.8, 81] | 2711 | 32736.19 | 163.681 | 63.606 | 225.4 | 10.0 | 17520.6 | 84.63 | 34269 | 22544 | 112.72 |
| never_manoeuvre | ok | 200 | 0.0 | [0.0, 1.9] | 220.02 | [197, 247] | 909 | 0.0 | 0.0 | 0.0 | 251.7 | 2.0 | 17359.6 | n/a | 0 | 0 | 0.0 |
| rule_based_industry | ok | 200 | 93.5 | [89.2, 96.2] | 1.49 | [0.833, 2.07] | 8747 | 12093.1 | 60.465 | 49.304 | 199.5 | 21.2 | 17668.2 | 48.37 | 12704 | 59681 | 298.4 |
| rule_based_conservative | ok | 200 | 91.5 | [86.8, 94.6] | 1.97 | [1.26, 2.61] | 8610 | 12852.65 | 64.263 | 49.245 | 202.2 | 23.8 | 17680.0 | 51.42 | 13134 | 59475 | 297.38 |
| ppo | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| recurrent_ppo | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| sac | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| dqn | unavailable: checkpoint not found: '' | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| es_policy_standin | ok | 200 | 83.0 | [77.2, 87.6] | 4.16 | [2.86, 5.68] | 8169 | 40990.35 | 204.952 | 8.863 | 201.1 | 20.6 | 17619.8 | 94.29 | 28111 | 0 | 0.0 |

**What the numbers show (actual):** never-manoeuvre loses every episode (collision ~step 70); random survives 1%; both rule-based agents
survive 93.5% (industry, 1e-4) and 91.5% (conservative, 1e-5) with ~1.5-2 collisions per 1000 threats; the difference between the two thresholds is
within the confidence intervals, and with a fixed 5 m sigma the two thresholds trigger at nearly the same miss distance (21 vs 23 m), so this
comparison is not meaningful until Member 2's covariance is used. About half of the rule-based burns are "unnecessary" by the 20 m criterion, and ~60 m/s of
Δv per episode is used, mostly because every pass within ~20 m of a 5 m-sigma estimate triggers a burn plus recovery burns (counted as unnecessary under the strict definition).
Mean return under the full reward: rule-based about -9 / -12, never-manoeuvre -97, random -148.

**Learner stand-in (ES, one training run, 80 iterations, not PPO):** 83% survival but with **0 pulses** and ~205 m/s of Δv per episode: it learned to evade without sensing
by continuously changing velocity, which defeats the generator's constant-velocity aiming (see README, "Notes for Member 1"). I treat this as an
environment/reward finding, not as a good policy; it also means the OrbitEnv reward ablation with this learner would be dominated by that behaviour. **The reward ablation on OrbitEnv has not been run**
(`experiments/ablation_orbit_env.py` is ready); the ablation results in sections 3 are from the mock environment only.
Re-run it with PPO (Member 4) and consider fuel-empty termination or a sensing requirement first.
