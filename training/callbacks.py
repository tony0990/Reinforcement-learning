"""SB3 callbacks (Member 4): periodic fixed-seed evaluation and the curriculum driver."""
from __future__ import annotations

import copy
import csv
from dataclasses import asdict
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from training.curriculum import CurriculumScheduler
from training.evaluation import evaluate


class PeriodicEvalCallback(BaseCallback):
    """Every eval_freq timesteps, evaluate on the TARGET config with fixed seeds.

    Training reward is not comparable between a run with and one without curriculum (they train on
    different difficulties); this curve is. Writes eval_log.csv, logs eval/* to TensorBoard and
    keeps best_model.zip (+ best_vecnormalize.pkl) by survival rate, then return."""

    def __init__(self, eval_env, eval_freq, n_episodes=20, seed=1000, out_dir=None, verbose=1):
        super().__init__(verbose)
        self.eval_env, self.eval_freq, self.n_episodes, self.seed = eval_env, eval_freq, n_episodes, seed
        self.out_dir = Path(out_dir) if out_dir else None
        self._last, self._last_eval, self._best, self._header = 0, -1, (-1.0, -1e18), False

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.eval_freq:
            self._last = self.num_timesteps
            self._run()
        return True

    def _on_training_end(self):
        if self.num_timesteps != self._last_eval:
            self._run()

    def _run(self):
        self._last_eval = self.num_timesteps
        vn = self.model.get_vec_normalize_env()
        if isinstance(self.eval_env, VecNormalize) and vn is not None:
            self.eval_env.obs_rms = copy.deepcopy(vn.obs_rms)
        res = evaluate(self.model, self.eval_env, self.n_episodes, self.seed)
        for k, v in res.items():
            self.logger.record(f"eval/{k}", v)
        if self.verbose:
            print(f"[eval @ {self.num_timesteps}] survival {res['survival_rate']:.2f}  "
                  f"return {res['mean_return']:.2f}  dv {res['mean_dv']:.1f} m/s  pulses {res['mean_pulses']:.0f}")
        if self.out_dir is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / "eval_log.csv", "a", newline="") as f:
            w = csv.writer(f)
            if not self._header and f.tell() == 0:
                w.writerow(["timesteps", *res.keys()])
            self._header = True
            w.writerow([self.num_timesteps, *res.values()])
        score = (res["survival_rate"], res["mean_return"])
        if score > self._best:
            self._best = score
            self.model.save(self.out_dir / "best_model")
            if vn is not None:
                vn.save(str(self.out_dir / "best_vecnormalize.pkl"))


class CurriculumCallback(BaseCallback):
    """Moves every training env to the next Stage when the CurriculumScheduler says so."""

    def __init__(self, scheduler: CurriculumScheduler, out_dir=None, verbose=1):
        super().__init__(verbose)
        self.sched = scheduler
        self.out_dir = Path(out_dir) if out_dir else None

    def _push(self):
        self.training_env.env_method("set_stage", asdict(self.sched.stage))

    def _log(self, why):
        if self.verbose:
            print(f"[curriculum @ {self.num_timesteps}] stage {self.sched.idx}: {self.sched.stage.name} ({why})")
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.out_dir / "curriculum_log.csv", "a") as f:
                f.write(f"{self.num_timesteps},{self.sched.idx},{self.sched.stage.name},{why}\n")

    def _on_training_start(self):
        self._push()
        self._log("start")

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.sched.record(info.get("stage", -1), not info.get("collision", False))
        if self.sched.maybe_promote(self.num_timesteps):
            self._push()
            self._log(self.sched.last_reason)
        return True

    def _on_rollout_end(self):
        self.logger.record("curriculum/stage", self.sched.idx)
        self.logger.record("curriculum/survival", self.sched.survival())
