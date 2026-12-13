# XAI report: DQN (models/dqn_gate)

3000 decisions from 10 episodes on configs/easy.yaml.

## Method 1: permutation feature importance
Share of decisions that change when this group of features is shuffled.

- satellite sat_vx: 41.9%
- satellite sat_vy: 40.5%
- satellite sat_x: 26.3%
- miss features (extra block): 22.0%
- threat rel_vx: 20.1%
- satellite sat_y: 19.9%
- threat valid: 18.9%
- threat rel_vz: 18.1%
- threat rel_vy: 17.9%
- satellite sat_vz: 5.8%
- satellite sat_z: 3.2%
- satellite fuel_fraction: 2.0%
- threat rel_y: 0.8%
- threat rel_x: 0.5%
- threat rel_z: 0.5%

## Method 2: rule-based explanation of each decision

Rule: is a tracked threat predicted to pass within 50 m in the next 20 s?

- burned, threat predicted close (justified): 208 (6.9%)
- burned, no close threat (wasted or blocked by the gate): 2622 (87.4%)
- coasted, threat predicted close (risky): 0 (0.0%)
- coasted, no close threat (correct): 170 (5.7%)

Example explanations:

- episode 0, step 90: threat in slot 0 is predicted to pass 2 m away in 12 s, so the agent chose to burn high (1.00) toward +y
- episode 0, step 91: threat in slot 0 is predicted to pass 10 m away in 11 s, so the agent chose to burn high (1.00) toward +y
- episode 0, step 92: threat in slot 0 is predicted to pass 18 m away in 10 s, so the agent chose to burn high (1.00) toward +y
- episode 0, step 0: agent asked to burn high (1.00) toward +y but no tracked threat is predicted within 50 m in 20 s (the burn gate blocks this burn)
- episode 0, step 1: agent asked to burn high (1.00) toward +y but no tracked threat is predicted within 50 m in 20 s (the burn gate blocks this burn)
- episode 0, step 2: agent asked to burn high (1.00) toward +y but no tracked threat is predicted within 50 m in 20 s (the burn gate blocks this burn)
- episode 0, step 105: agent chose to coast: no tracked threat is predicted within 50 m in 20 s
- episode 0, step 106: agent chose to coast: no tracked threat is predicted within 50 m in 20 s
- episode 0, step 107: agent chose to coast: no tracked threat is predicted within 50 m in 20 s
