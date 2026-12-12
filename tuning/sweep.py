"""Hyperparameter study for DQN and SAC with Optuna (Member 5).

python -m tuning.sweep --algo dqn --trials 10 --steps 30000
python -m tuning.sweep --algo sac --trials 6  --steps 8000     # SAC is slow on CPU, keep it small

Each trial trains a fresh agent with a different learning rate, discount factor (gamma) and
network size, then tests it on fixed seeds. Results go to tuning_results/<algo>.csv.
"""
import argparse
import os

import optuna
import pandas as pd

from agents import dqn, sac

TEST_SEEDS = range(100, 105)     # same seeds for every trial, so trials are comparable


def test(model, make_env):
    """Mean return, collision rate and mean total dv on the fixed test seeds."""
    env = make_env()
    rets, hits, dvs = [], 0, []
    for s in TEST_SEEDS:
        obs, _ = env.reset(seed=s)
        done, total, dv = False, 0.0, 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            total, dv, done = total + r, dv + info["dv"], term or trunc
        rets.append(total)
        dvs.append(dv)
        hits += bool(info["collision"])
    return sum(rets) / len(rets), hits / len(rets), sum(dvs) / len(dvs)


def objective_for(algo, config, steps, reward="default"):
    mod = dqn if algo == "dqn" else sac

    def objective(trial):
        lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        gamma = trial.suggest_float("gamma", 0.9, 0.999)
        width = trial.suggest_categorical("net_width", [64, 128, 256])
        model = mod.train(config, steps, lr=lr, gamma=gamma, net=(width, width),
                          seed=trial.number, save=f"models/{algo}_trial{trial.number}", reward=reward)
        ret, coll, dv = test(model, lambda: mod.make_env(config, reward=reward))
        trial.set_user_attr("collision_rate", coll)
        trial.set_user_attr("mean_dv", dv)
        return ret          # higher is better

    return objective


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "sac"], required=True)
    ap.add_argument("--config", default="configs/easy.yaml")
    ap.add_argument("--reward", choices=["default", "v1"], default="default")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--steps", type=int, default=30_000)
    args = ap.parse_args()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective_for(args.algo, args.config, args.steps, args.reward), n_trials=args.trials)

    os.makedirs("tuning_results", exist_ok=True)
    df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    df.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in df.columns]
    df = df.rename(columns={"value": "mean_return"})
    name = args.algo if args.reward == "default" else f"{args.algo}_{args.reward}"
    df.to_csv(f"tuning_results/{name}.csv", index=False)
    print(df.sort_values("mean_return", ascending=False).to_string(index=False))
    print("best:", study.best_params)