"""Train PPO / Recurrent PPO on ORBIT-RL, with or without curriculum (Member 4).

Run from the project folder:

  python -m training.train --algo ppo  --curriculum    --run-name ppo_curr
  python -m training.train --algo ppo  --no-curriculum --run-name ppo_nocurr
  python -m training.train --algo rppo --curriculum    --run-name rppo_curr
  python -m training.train --algo ppo --config configs/easy.yaml --no-curriculum --total-timesteps 50000   # quick test

Plug in the other members' modules (nobody's code is edited; each env builds them itself):
  --reward member3 (default)                Member 3's reward, configured for OrbitEnv; stops with an error if
                                            their package cannot be found (use --reward placeholder to opt out)
  --reward module:function_or_class         any other reward   (--reward-kwargs '{"w_fuel": 0.5}')
  --sensor/--tracker/--shield module:Class  Member 2's modules (--sensor-kwargs '{"range_m": 800000}')
  --extra-path DIR                          folder to add to sys.path (repeatable), e.g. where rewards/ lives
The startup banner lists what is really plugged in and warns about stubs.

  tensorboard --logdir runs

Outputs in runs/<run-name>/: model.zip, vecnormalize.pkl (needed to run the model!), best_model.zip,
best_vecnormalize.pkl, eval_log.csv, curriculum_log.csv, monitor/*.csv, tb/, args.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["ppo", "rppo"], default="ppo")
    ap.add_argument("--config", default="configs/default.yaml", help="base config the agent trains on (stages override it)")
    ap.add_argument("--eval-config", default="configs/default.yaml", help="fixed target config for the learning curves")
    ap.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--curriculum-file", default=None, help="default: configs/curriculum.yaml")
    ap.add_argument("--schedule", choices=["adaptive", "fixed"], default="adaptive",
                    help="adaptive = promote on survival rate (or timeout); fixed = timeout only")
    ap.add_argument("--total-timesteps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--vec", choices=["dummy", "subproc"], default="dummy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-freq", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--reward", default="member3",
                    help="'member3' (default; fails loudly if their package is missing), 'placeholder' "
                         "(Member 1's default_reward, on purpose), or 'module:name'")
    ap.add_argument("--sensor", default=None, help="'module:Class' (default: stub RangeSensor, no noise)")
    ap.add_argument("--tracker", default=None, help="'module:Class' (default: stub HoldTracker)")
    ap.add_argument("--shield", default=None, help="'module:Class' (default: IdentityShield)")
    for k in ("reward", "sensor", "tracker", "shield"):
        ap.add_argument(f"--{k}-kwargs", type=json.loads, default=None, metavar="JSON")
    ap.add_argument("--extra-path", action="append", default=[], help="added to sys.path (repeatable)")
    ap.add_argument("--burn-gate", action=argparse.BooleanOptionalAction, default=True,
                    help="allow thrust only when a tracked threat is predicted to pass close (stops blind dodging)")
    ap.add_argument("--threat-features", action=argparse.BooleanOptionalAction, default=True,
                    help="add time-to-closest-approach and miss vector of each threat to the observation")
    ap.add_argument("--gate-radius", type=float, default=50.0, help="metres")
    ap.add_argument("--gate-horizon", type=float, default=20.0, help="seconds")
    ap.add_argument("--lr", type=float, default=None, help="constant LR override (default: linear decay from 3e-4)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    # imports after parsing so --help is instant
    from stable_baselines3.common.callbacks import CallbackList

    from agents.ppo import DEFAULT_HPARAMS, make_ppo
    from agents.ppo_recurrent import make_recurrent_ppo
    from training.callbacks import CurriculumCallback, PeriodicEvalCallback
    from training.components import build_env, describe, find_member3
    from training.curriculum import CurriculumScheduler, load_stages
    from training.envs import build_eval_env, build_vec_env

    name = args.run_name or f"{args.algo}_{'curr' if args.curriculum else 'nocurr'}_s{args.seed}"
    run = Path(args.out) / name
    run.mkdir(parents=True, exist_ok=True)

    extra = list(args.extra_path)
    if args.reward == "member3":
        found = find_member3()                      # raises ImportError with instructions if missing
        if found:
            extra.append(found)                     # so worker processes find it too
    args.extra_path = extra
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))
    components = {k: getattr(args, k.replace("-", "_")) for k in
                  ("reward", "reward_kwargs", "sensor", "sensor_kwargs", "tracker", "tracker_kwargs",
                   "shield", "shield_kwargs", "extra_path",
                   "burn_gate", "threat_features", "gate_radius", "gate_horizon")}
    probe = build_env(args.config, components)      # fails here, not inside a worker, if a spec is wrong
    print("plugged in:\n  " + "\n  ".join(describe(probe)))
    print(f"  burn gate: {args.burn_gate}, threat features: {args.threat_features}")
    probe.close()

    stages, window = (load_stages(args.curriculum_file, args.total_timesteps, args.schedule == "fixed")
                      if args.curriculum else ([], 0))
    venv = build_vec_env(args.config, args.n_envs, args.seed, args.vec,
                         components=components, initial_stage=asdict(stages[0]) if stages else None,
                         log_dir=run / "monitor", gamma=DEFAULT_HPARAMS["gamma"])
    eval_env = build_eval_env(args.eval_config, components)

    hp = {} if args.lr is None else {"learning_rate": args.lr}
    make = make_ppo if args.algo == "ppo" else make_recurrent_ppo
    model = make(venv, tensorboard_log=str(run / "tb"), seed=args.seed, device=args.device, **hp)

    cbs = [PeriodicEvalCallback(eval_env, args.eval_freq, args.eval_episodes, out_dir=run)]
    if stages:
        cbs.append(CurriculumCallback(CurriculumScheduler(stages, window), out_dir=run))
    model.learn(args.total_timesteps, callback=CallbackList(cbs), tb_log_name="train")

    model.save(run / "model")
    venv.save(str(run / "vecnormalize.pkl"))
    print(f"saved to {run}")
    venv.close()
    eval_env.close()


if __name__ == "__main__":     # required on Windows (spawn) when --vec subproc
    main()
