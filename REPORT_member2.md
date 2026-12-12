# Member 2: sensing, tracking and safety

The Word report in the submission package contains the full methods, results, limitations and reproduction commands.

## Full-horizon survival (20 held-out episodes per case)

| Method | Easy | Default | Attack |
|---|---:|---:|---:|
| Coasting + sensing | 0% (0–16) | 0% (0–16) | 0% (0–16) |
| Shield | 100% (84–100) | 50% (30–70) | 0% (0–16) |
| Rule, Pc > 1e-4 | 100% (84–100) | 35% (18–57) | 0% (0–16) |
| Rule, Pc > 1e-5 | 100% (84–100) | 35% (18–57) | 0% (0–16) |
| Rule + shield | 100% (84–100) | 55% (34–74) | 0% (0–16) |
| Oracle detection + shield | 100% (84–100) | 100% (84–100) | 55% (34–74) |

Parentheses contain 95% Wilson intervals. Sensor calibration is synthetic. Oracle detection is an ablation, not a physical radar claim.

Selected pulse interval: 2 seconds, using development seeds only. The baseline
study had 122 passing tests; the current source review passes 128 tests,
including the optional experiments and malformed-measurement regressions.

The Word report and slides describe the original 360-episode baseline study.
Later optional sensing/reward experiments are documented separately and have
not replaced the default settings. See `docs/member2_review.txt` for the latest review.

The code integrates full tracker covariance into Member 3 assessments and manoeuvre selection, isolates evaluation truth from policy input, and counts one miss event per threat.

Raw evidence: `results/member2/submission_study/`. See `docs/member2_member3_integration.md` for handoff and `README_member2.md` for operation.
