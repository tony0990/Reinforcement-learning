# ORBIT-RL: merged project

All commands run from this folder. Python 3.10 or newer. These commands have not been run on the merged folder yet.

## Who owns what
| Member | Folders |
|---|---|
| 1 | env/ threats/ render/ configs/ demo.py |
| 2 | no code in the repository yet (the stubs in env/interfaces.py are used) |
| 3 | orbit_rl_member3_repo_branch/ (rewards, rule-based baseline, evaluation) |
| 4 | agents/ppo*.py training/ configs/curriculum.yaml tests/test_ppo.py results/ |
| 5 | agents/sac.py agents/dqn.py wrappers/ tuning/ tuning_results/ |

## 1. Install
    python -m venv .venv
    .venv\Scripts\activate            (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt

## 2. Check before training
    python -m tests.test_core
    python -m tests.test_discrete_actions
    python -m tests.test_ppo
    python -m pytest orbit_rl_member3_repo_branch/tests/member3

## 3. Train (Member 4)
    python -m training.train --algo ppo  --curriculum    --run-name ppo_curr
    python -m training.train --algo ppo  --no-curriculum --run-name ppo_nocurr
    python -m training.train --algo rppo --curriculum    --run-name rppo_curr
    tensorboard --logdir runs

Quick trial first:

    python -m training.train --algo ppo --config configs/easy.yaml --no-curriculum --total-timesteps 50000 --run-name trial

## 4. Evaluate and plot (Member 4 models)
    python -m training.evaluate_member3 --run ppo_curr=runs/ppo_curr --run ppo_nocurr=runs/ppo_nocurr --run rppo_curr=runs/rppo_curr
    python -m training.plot_curves runs/ppo_curr runs/ppo_nocurr runs/rppo_curr

## 5. Member 5
    python -m agents.sac
    python -m agents.dqn
    python -m tuning.sweep --algo dqn --trials 10 --steps 30000      (overwrites tuning_results/dqn.csv)

## 6. Member 3's own evaluation script
It needs their folder on the import path.

PowerShell:

    $env:PYTHONPATH = "orbit_rl_member3_repo_branch;."
    python -m experiments.run_orbit_env_eval --episodes 200 --sac models/sac.zip

Linux/macOS:

    PYTHONPATH=orbit_rl_member3_repo_branch:. python -m experiments.run_orbit_env_eval --episodes 200 --sac models/sac.zip

Do not pass Member 4 models to its --ppo / --recurrent_ppo flags; use section 4.

## Known gaps
- Member 5's agents train on the placeholder reward, Member 4's on Member 3's reward, so their returns are not comparable.
- Member 3's script cannot evaluate the DQN model as is (it is not given the discrete action map).
- results/fuel_sweep/ was produced before the blind-dodge fix. Use `--out runs/fuel_sweep_v2` for a new sweep.
