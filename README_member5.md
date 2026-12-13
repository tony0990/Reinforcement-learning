# Member 5: SAC, DQN and Hyperparameter Study

Part of ORBIT-RL (satellite collision avoidance with reinforcement learning).
Owner: Member 5 (Sandy Hany Sadek). Branch: `member5`. Pull request: #2 into `main`.

## 1. Assigned work (from the team plan)

| Deliverable | Status |
|---|---|
| `wrappers/discrete_actions.py` (discrete action wrapper) | Done |
| `agents/sac.py` (SAC agent) | Done |
| `agents/dqn.py` (DQN agent on the wrapper) | Done |
| Hyperparameter study (Optuna: learning rate, discount factor, network size) | Done, for both reward versions |
| Unit tests for my own module | Done: wrapper, agents and burn gate |
| Report section | Written (separate document) |
| Presentation slides | Not done yet |
| Demo video | Waiting for Member 1's recorder |

## 2. Dependencies: what I used from other members

| Member | What I took | How it is used |
|---|---|---|
| Member 1 | `OrbitEnv`, `configs/easy.yaml`, interface stubs in `env/interfaces.py`, the `info` dict (`dv`, `fuel_left`, `min_miss`, `collision`, `pulses`) | Every agent, sweep and baseline runs on this environment. |
| Member 3 | Reward v1 (`OrbitReward`, `make_reward_for_env`, folder `orbit_rl_member3_repo_branch/rewards/`) | Selected with `--reward v1`. Without the flag the placeholder reward from `env/interfaces.py` is used. |
| Member 2 | Sensing, tracking and safety code is merged into the repo | **Not used yet.** All my experiments use the stub sensor and tracker, and no safety shield. |
| Member 4 | The idea of a burn gate and of readable threat features (`training/dodge.py` on branch `feature/member-4`) | Not imported. `wrappers/burn_gate.py` is an independent implementation of the same idea (section 9). |

Notes for others:
* Member 3's evaluator needs a DQN action map. Please pass `dqn_action_map=make_action_map(5)` (from `wrappers.discrete_actions`) in `build_registry`. The `auto_pulse_every` value must match training (5).
* My checkpoints are in `models/` locally and are not committed (`models/` and `*.zip` are in `.gitignore`).

## 3. What I built

### 3.1 Discrete action wrapper (`wrappers/discrete_actions.py`)
Turns the continuous action `[dvx, dvy, dvz, pulse]` into `Discrete(20)`:
* 0 = coast
* 1 to 18 = burn, 3 strengths (0.25, 0.5, 1.0 of max Δv) × 6 directions (±x, ±y, ±z), no pulse
* 19 = pulse only

`DiscreteActions(env, auto_pulse_every=N)` adds a sensing pulse every N steps (DQN uses N = 5). `make_action_map(...)` returns an int to action callable for Member 3's evaluator.

### 3.2 DQN (`agents/dqn.py`)
Stable-Baselines3 DQN with MlpPolicy on the wrapper. Defaults: 50,000 steps, lr 1e-4, gamma 0.99, network (128, 128), buffer 100k, batch 64.

### 3.3 SAC (`agents/sac.py`)
Stable-Baselines3 SAC on the continuous environment. Defaults: lr 3e-4, gamma 0.99, network (256, 256), buffer 100k, batch 256.

### 3.4 Shared helper (`agents/common.py`)
`make_orbit_env(config, reward)` builds the environment with the placeholder reward or Member 3's reward v1.

### 3.5 Hyperparameter study (`tuning/`)
* `tuning/sweep.py`: Optuna (TPE, seed 0). Searches learning rate (1e-5 to 1e-3, log), discount factor (0.9 to 0.999) and network width (64, 128, 256). Each trial is tested on fixed seeds 100 to 104, and results go to `tuning_results/<algo>.csv` (`<algo>_v1.csv` for reward v1).
* `tuning/baselines.py`: random agent and idle agent ("never manoeuvre") on the same test seeds.

### 3.6 Tests (`tests/test_discrete_actions.py`)
Checks the 20-action table (coast, pulse, one burn entry) and runs every action in the environment.

## 4. How to run

Run everything from the repository root.

```
pip install stable-baselines3 optuna pandas

python -m tests.test_discrete_actions

python -m agents.dqn --config configs/easy.yaml --steps 50000 --seed 0 --reward v1
python -m agents.sac --config configs/easy.yaml --steps 50000 --seed 0 --reward v1

python -m tuning.sweep --algo dqn --trials 10 --steps 30000 --reward v1
python -m tuning.sweep --algo sac --trials 6  --steps 8000  --reward v1
python -m tuning.baselines --reward v1
```

Drop `--reward v1` to use the placeholder reward.

## 5. Results (easy config, 5 test episodes, seeds 100 to 104)

Total fuel budget is about 205.6 m/s of Δv. "Collision rate" is the fraction of the 5 test episodes that ended in a collision.

### 5.1 Placeholder reward

| Agent | Mean return | Collision rate | Mean Δv (m/s) |
|---|---|---|---|
| Random | -77.30 | 0.60 | 196.47 |
| Idle (never manoeuvre) | -99.28 | 1.00 | 0.00 |
| SAC, best trial (3) | -8.29 | 0.00 | 107.2 |
| DQN, best trials (5, 8, 2) | n/a | 0.60 | 8 to 30 |

SAC (6 trials): all trials had 0 collisions, but Δv was 107 to 206 m/s, and three trials used the whole tank. DQN (10 trials): best three trials collided in 0.6 of episodes with low Δv, seven collided in 0.8, two in 1.0.

### 5.2 Reward v1 (Member 3)

| Agent | Mean return | Collision rate | Mean Δv (m/s) |
|---|---|---|---|
| Random | -109.03 | 0.60 | 196.47 |
| Idle | -96.11 | 1.00 | 0.00 |
| SAC trial 5 (best) | -21.36 | 0.00 | 117.2 |
| SAC trial 1 | -37.28 | 0.00 | 174.3 |
| SAC trial 4 | -42.25 | 0.00 | 205.6 |
| SAC trial 2 | -43.98 | 0.20 | 121.3 |
| SAC trial 0 | -45.07 | 0.00 | 205.6 |
| SAC trial 3 | -46.20 | 0.40 | 50.8 |
| DQN trial 4 (best) | -74.50 | 0.80 | 6.35 |
| DQN, other 9 trials | n/a | 1.00 | 0.25 to 3.75 |

## 6. Findings

1. **SAC survives, but by burning fuel.** It reaches 0 collisions in most trials, yet it spends 107 to 206 m/s of Δv. It has learned that moving constantly is cheaper than a collision, not how to dodge a specific threat.
2. **DQN did not learn to avoid threats.** Under reward v1 nine of ten trials collide in every episode with almost no Δv, which is the same behaviour as the idle agent. The best trial (0.8) is likely luck: re-running its settings gave 1.0, and training for 150k steps did not help.
3. **The environment has a shortcut.** Member 3's README notes that threats are aimed using a constant-velocity extrapolation of the satellite, so an agent that keeps changing velocity dodges without sensing. This matches what SAC does.
4. **Untested idea for DQN:** threat positions are divided by the 800 km sensor range, so nearby threats become tiny numbers (around 1e-4) and may be invisible to the network. Observation normalisation is the next thing to try.
5. **Small sample.** 5 test episodes per trial is noisy. Differences of one episode should not be over-read.

## 7. Bugs found and fixed along the way

* DQN was trained with auto-pulse every 5 steps but tested without it, which invalidated the first DQN sweep. Fixed by making `auto_pulse=5` the default in `make_env`, and the DQN sweep was re-run.
* `info["dv"]` is per step, not cumulative, so the first evaluation printout showed `dv 0.00`. The evaluation now sums it and also prints fuel left.

## 8. Remaining work

* Get the Pull Request #2 reviewed by another member and merged (I do not merge it myself).
* Agree one environment stack (features and gate) with Members 3 and 4, then open a pull request for branch `member5-features`.
* Evaluate every agent with Member 3's suite on the same wrappers. My checkpoints need the same wrappers, the 111-number observation and, for DQN, `make_action_map(5)`.
* Demo video (needs Member 1's recorder).
* Repeat with more seeds, on harder configurations, and with Member 2's sensor, tracker and shield.

## 9. Update: observation features and burn gate (branch `member5-features`)

Sections 5 and 6 point to two causes: nearby threats are almost invisible in the raw observation, and the environment lets an agent dodge without sensing. This branch removes both.

New wrappers in `wrappers/`, switched on by `agents/common.py`:

* `miss_features.py`: time of closest approach, miss distance, escape direction and needed Δv per threat slot. Observation grows from 63 to 111 numbers.
* `fuel_limit.py`: the episode ends when the fuel is empty, with a penalty of 50.
* `reward_scale.py`: reward times 0.1 during training only.
* `burn_gate.py`: thrust is zeroed unless a tracked threat is predicted to pass within 50 m during the next 20 s. Same idea as Member 4's `training/dodge.py`, written independently. The agent picks the direction and strength of a burn, not when to burn.
* `dv_scale.py`, `dv_penalty.py`, `auto_pulse.py`: earlier attempts to reduce fuel use (used by SAC).
* `tuning/oracle_check.py`: hand-written reference policy (0.00 collisions, 5.6 m/s on easy).

`agents/dqn.py` and `agents/sac.py` now train longer, save the best model during training (`models/<tag>_best/best_model.zip`) and a checkpoint every 10,000 steps, and print the evaluation of the last and best model on 50 episodes. Flag `--gate` turns the gate on.

```
python -m tests.test_burn_gate
python -m tests.test_agents
python -m agents.dqn --steps 300000 --gate --tag dqn_gate
python -m agents.sac --steps 150000 --gate --tag sac_gate
```

Results on `configs/easy.yaml`, reward v1, last model, 50 test episodes (seeds from 100000):

| Run | Collision rate | Mean Δv (m/s) |
|---|---|---|
| Oracle (hand-written) | 0.00 | 5.6 |
| Rule-based, Member 3 (from Member 4's table) | 0.00 | 11.2 |
| DQN, new features, no gate | 0.02 to 0.04 | 132 to 178 |
| DQN, features and gate, seed 0 | 0.00 | 26.1 |
| DQN, features and gate, seed 1 | 0.00 | 27.0 |
| SAC, features and gate | 0.00 | 22.6 |

Limits: one run per setting; the gate is a hand-written rule; these numbers use a different observation and end the episode on empty fuel, so they are not comparable with sections 5 and 6, and the rows from Members 3 and 4 come from their own evaluation. The best-model callback chooses on 10 episodes, which is noisy, so the last model is reported. The sweeps in section 5 were not repeated with the new setup (`tuning/sweep.py` still uses the old `train` signature).
