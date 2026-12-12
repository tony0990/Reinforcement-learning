# Member 2 and Member 3 integration

The local source integration and tests are complete. Teammate review/merge has
not been claimed. Historical Member 3 study numbers remain historical evidence.

## What changed

- `baselines/rule_based.py`: optional full covariance on tracks, an info-aware
  parser and covariance forwarding for every risk assessment and candidate burn.
- `experiments/orbit_env_setup.py`: `Member2Env` factory, real predictor and
  aligned metadata parsing. Shielding is explicitly opt-in for fair comparisons.
- `eval/orbit_env_probe.py`: an agent-info whitelist, collision tracking status
  for diagnostics, and exactly one realised miss event per object.
- `eval/runner.py` and `eval/metrics.py`: energy, intervention, elapsed-step and
  collision tracking statistics. The old hard-coded 15 m statistic is now
  explicitly named `fraction_below_15m`, not incorrectly called a hard-body rate.
- `rewards/config.py`: package-relative fallback for a reward YAML opened from
  the repository root. The Member 2 preset uses 0.0005 reward/J for pulse energy.
- `rewards/reward.py`: station keeping reads only the position part of the
  six-state satellite vector, excluding velocity from a distance in metres.
- `experiments/run_orbit_env_eval.py`: `--shield` option and current experiment metadata.

## Run

Use `.venv/Scripts/python.exe experiments_member2.py` from the repository root
to reproduce the completed Member 2 study. It imports Member 3's nested source
directory, uses its actual `evaluate_many` and `RuleBasedAgent`, and saves fresh
results without rewriting its historical result tables.

For the general Member 3 evaluator:

```powershell
.\.venv\Scripts\python.exe orbit_rl_member3_repo_branch/experiments/run_orbit_env_eval.py --episodes 20 --config configs/easy.yaml --out results/member2/member3_general
```

Add `--shield` to apply the shield to all evaluated agents. Missing trained
checkpoints remain explicitly unavailable. The Member 2 study does not require them.

## Evidence and interpretation

`results/member2/submission_study/` has 360 held-out test episodes, development
tuning, per-episode CSVs, aggregate metrics and figures. Test seeds never select
the pulse interval. Each cost total is for the observed episode duration, which
can end early. The perfect-detection case is an oracle ablation with sensor
noise retained. It is not an implemented physical radar specification.

The covariance follows [x,y,z,vx,vy,vz], and is relative to an exactly known
satellite state. Policy metadata includes only estimated telemetry. True miss
distances, threat counts and collision diagnostics remain evaluation-only.

## Arabic handoff message

«ربطت الـKalman covariance ودالة Pc بشغلك فعليًا، بما في ذلك اختيار حركة
التفادي. دالة إنشاء البيئة بقت تستخدم Member2Env، والـshield اختياري.
ضبطت تكلفة النبضة بالجول مع الحفاظ على نفس تكلفة 10 J السابقة، وفصلت بيانات
الحقيقة الخاصة بالتقييم عن مدخلات الـagent. كمان أصلحت تكرار عد نفس الجسم في
توزيع miss distance. الاختبارات المشتركة الحالية 128 ناجحين. نتائج الدراسة الأصلية في
results/member2/submission_study، والنتائج القديمة محفوظة بسياقها الأصلي.»
