| Agent | Survival (95% CI) | Collisions / 1000 threats | Return | Episode length | dv m/s | Unnecessary burns | Precision | Recall | ms / decision | Training steps | Training h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q-learning | 65% (52%-76%) | 6.6 | -78.2 | 481 | 75.1 | 0.05 | 0.95 | 0.47 | 0.012 | 3.55M | 0.58 |
| SARSA | 67% (54%-77%) | 5.9 | -94.7 | 497 | 121.4 | 0.18 | 0.82 | 0.91 | 0.013 | 3.97M | 0.66 |
| DQN | 52% (39%-64%) | 10.9 | -87.6 | 425 | 75.1 | 0.14 | 0.86 | 0.71 | 0.351 | 3.00M | 1.38 |
| A2C | 58% (46%-70%) | 7.1 | -110.4 | 464 | 176.1 | 0.45 | 0.55 | 0.49 | 0.360 | 3.50M | 1.20 |
| PPO | 63% (51%-74%) | 6.5 | -105.2 | 493 | 183.1 | 0.47 | 0.53 | 0.65 | 0.353 | 2.30M | 0.93 |
| Recurrent PPO | 60% (47%-71%) | 7.1 | -110.2 | 492 | 187.9 | 0.45 | 0.55 | 0.69 | 0.844 | 2.00M | 2.73 |
| SAC | 52% (39%-64%) | 11.0 | -108.8 | 443 | 169.9 | 0.43 | 0.57 | 0.90 | 0.357 | 0.80M | 2.02 |
| MAPPO | 75% (63%-84%) | 3.9 | -98.4 | 517 | 182.8 | 0.46 | 0.54 | 0.62 | 0.359 | 1.51M | 0.59 |
| Rule-based | 68% (56%-79%) | 4.9 | -94.3 | 519 | 139.5 | 0.40 | 0.60 | 0.74 | 6.919 | n/a | n/a |
| Never manoeuvre | 0% (0%-6%) | 339.0 | -99.1 | 33 | 0.0 | n/a | n/a | 0.00 | 0.001 | n/a | n/a |
| Random | 2% (0%-9%) | 52.2 | -125.9 | 178 | 66.2 | 0.14 | 0.86 | 0.93 | 0.004 | n/a | n/a |

| Fleet experiment | Collisions / sat-hour | Orbit crossings | Crossing collisions | Dodges | Agent dv / sat-hour | Station-keeping dv / sat-hour |
|---|---|---|---|---|---|---|
| All agents, shared sensing + right of way | 4.34 | 7 | 0 | 5209 | 760.5 | 96.3 |
| 4x MAPPO (cooperative) | 3.42 | 3 | 0 | 3142 | 701.2 | 72.8 |
| 4x MAPPO, no shared sensing | 3.58 | 3 | 0 | 2617 | 726.0 | 78.0 |
| 4x MAPPO, no right of way | 3.42 | 3 | 0 | 3142 | 701.2 | 72.8 |
| 4x PPO (independent) | 3.74 | 5 | 0 | 3064 | 767.5 | 80.5 |
| 4x coasting, no debris, right of way | 0.00 | 18 | 0 | 0 | 5.8 | 7.7 |
| 4x coasting, no debris, no right of way | 1.89 | 18 | 18 | 0 | 0.0 | 0.0 |

| Agent | Rule surrogate R2 | Mean abs. error (m/s) |
|---|---|---|
| Q-learning | 0.87 | 0.092 |
| SARSA | 0.37 | 0.109 |
| DQN | 0.25 | 0.277 |
| A2C | 0.02 | 0.049 |
| PPO | 0.05 | 0.207 |
| Recurrent PPO | 0.09 | 0.193 |
| SAC | 0.20 | 0.242 |
| MAPPO | 0.08 | 0.231 |
