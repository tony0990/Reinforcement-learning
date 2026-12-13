# XAI report: SAC (models/sac_gate)

3000 decisions from 10 episodes on configs/easy.yaml.

## Method 1: permutation feature importance
Share of decisions that change when this group of features is shuffled.

- satellite sat_vx: 77.4%
- satellite sat_vy: 72.0%
- satellite sat_vz: 70.6%
- satellite sat_x: 61.7%
- satellite sat_y: 52.3%
- satellite sat_z: 46.4%
- threat rel_vz: 33.8%
- threat rel_vy: 33.6%
- miss features (extra block): 32.9%
- threat rel_vx: 31.8%
- threat valid: 28.2%
- satellite fuel_fraction: 1.7%
- threat rel_z: 0.4%
- threat rel_x: 0.4%
- threat rel_y: 0.1%

## Method 2: rule-based explanation of each decision

Rule: is a tracked threat predicted to pass within 50 m in the next 20 s?

- burned, threat predicted close (justified): 184 (6.1%)
- burned, no close threat (wasted or blocked by the gate): 2816 (93.9%)
- coasted, threat predicted close (risky): 0 (0.0%)
- coasted, no close threat (correct): 0 (0.0%)

Example explanations:

- episode 0, step 90: threat in slot 0 is predicted to pass 2 m away in 12 s, so the agent chose to burn strength 1.49 mainly toward -z
- episode 0, step 91: threat in slot 0 is predicted to pass 17 m away in 11 s, so the agent chose to burn strength 1.60 mainly toward -z
- episode 0, step 92: threat in slot 0 is predicted to pass 29 m away in 10 s, so the agent chose to burn strength 1.34 mainly toward +x
- episode 0, step 0: agent asked to burn strength 1.14 mainly toward -x but no tracked threat is predicted within 50 m in 20 s (the burn gate blocks this burn)
- episode 0, step 1: agent asked to burn strength 1.14 mainly toward -x but no tracked threat is predicted within 50 m in 20 s (the burn gate blocks this burn)
- episode 0, step 2: agent asked to burn strength 1.14 mainly toward -x but no tracked threat is predicted within 50 m in 20 s (the burn gate blocks this burn)
