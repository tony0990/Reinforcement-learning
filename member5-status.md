# Member 5 status (Sandy), as of 2026-12-13 evening

Role: SAC, DQN, discrete action wrapper, hyperparameter study (ORBIT-RL). Repo: github.com/tony0990/Reinforcement-learning.
Sandy works in Egyptian Arabic; code, report, README and slides are in English.

## Branches
- `member5` = Pull Request #2 into `main` (wrapper, DQN, SAC, sweep, baselines, reward v1 switch, tests, README_member5.md). Open, waiting for a teammate to review and merge. Sandy never merges her own PR.
- `member5-features` = newer work, no PR yet on purpose (it changes the observation, 63 to 111 numbers, and ends the episode on empty fuel). Open a PR only after agreeing the shared env stack with Members 3 and 4.
- `feature/member-3` (nothing new) and `feature/member-4` (PPO, recurrent PPO, curriculum, `training/dodge.py` burn gate and threat features, evaluation results) exist on GitHub. `main` has nothing new.

## Done
- `wrappers/discrete_actions.py` (20 actions), `agents/dqn.py`, `agents/sac.py`, `agents/common.py`, `tuning/sweep.py`, `tuning/baselines.py`
- On `member5-features`: `wrappers/miss_features.py`, `fuel_limit.py`, `reward_scale.py`, `dv_scale.py`, `dv_penalty.py`, `auto_pulse.py`, `burn_gate.py`, `tuning/oracle_check.py`; `--gate` flag; best-model saving (EvalCallback) and checkpoints; evaluation on 50 episodes of last and best model
- Tests: `tests/test_discrete_actions.py`, `tests/test_agents.py`, `tests/test_burn_gate.py` (updated test_agents for the new `train(tag=...)` signature, to be run and committed by Sandy)
- Report (Claude Doc) https://claude.ai/artifact/7nrLhLhDEU4LXQTPGSPxWR now has section 6 (features and gate) and limitations renumbered to 7
- Slides (10 slides) https://claude.ai/artifact/GERcNkk46os3Cc8ZoCjtta
- `README_member5.md` updated with section 9 (features and gate)

## Results (easy config, reward v1)
First setup (raw observation, 5 test episodes): idle -96.11 / collision 1.00 / dv 0; random -109.03 / 0.60 / 196.47; SAC best -21.36 / 0.00 / dv 117.2 (burns most of the tank); DQN best -74.50 / 0.80 / dv 6.35 (others collide in every episode).
Features and gate (last model, 50 episodes, seeds from 100000): DQN no gate collision 0.02 to 0.04, dv 132 to 178; DQN + gate seed 0: 0.00 / 26.1; DQN + gate seed 1: 0.00 / 27.0; SAC + gate: 0.00 / 22.6. References: Oracle 0.00 / 5.6; rule-based (Member 3, from Member 4's table) 0.00 / 11.2; PPO (Member 4) collision 0.28 to 0.32 / dv 10.7 to 12.4.
Caveats: gate is a hand-written rule (idea from Member 4); one run per setting; observation and episode rules differ from the first tables; Members 3 and 4 rows come from their own evaluation suite.

## Still to do
1. Teammate reviews and merges PR #2.
2. Copy models (`models/*_best/best_model.zip`, `models/*.zip`) to Drive and send to Member 3. Their evaluator needs the same wrappers, the 111-number observation and, for DQN, `make_action_map(5)` from `wrappers/discrete_actions.py` in `build_registry`.
3. Tell Members 3 and 4 about the env-stack change; agree one stack (features + gate) for PPO, SAC, DQN.
4. Run `python -m tests.test_agents` and `python -m tests.test_burn_gate` on her machine; commit and push to `member5-features`. (`tests/test_burn_gate.py` printed nothing once, possibly an empty file.)
5. `tuning/sweep.py` still uses the old `train` signature; fix before re-running (it overwrites `tuning_results/dqn.csv`).
6. Demo video needs Member 1's recorder (not in the repo yet).
7. After the final results: clean up `dv_scale.py`, `dv_penalty.py` if unused (sac.py imports them).

## Notes
- Models (`models/`, `*.zip`) and `tb/` are git-ignored. Run everything from the repo root; reward v1 lives in `orbit_rl_member3_repo_branch/rewards/`.
- Step counts of the SAC gate run (150,000) and DQN gate runs (300,000) are what was suggested in chat; Sandy should confirm.
