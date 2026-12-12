"""Opt-in Member 2 integration. Run: python -m member2 --steps 60"""
import argparse
import numpy as np

from env.interfaces import IdentityShield
from env.orbit_env import OrbitEnv, load_config
from env.dynamics import mean_motion
from safety import CollisionPredictor, SafetyShield
from safety.efficient_shield import EfficientShield
from sensing import ActiveSensor, SensorConfig, powered_sensor
from sensing.adaptive import AdaptiveEnergyPolicy
from tracking import KalmanTracker, TrackerConfig


class Member2Env(OrbitEnv):
    """Reuse Member 1's physics; add lifecycle, sensor-energy and track metadata.

    The action and observation spaces are unchanged. Tracking uncertainty is
    available through info['track_estimates'], aligned with observation slots.
    """

    def __init__(self, config=None, render_mode=None, *, sensor_config=None,
                 tracker_config=None, shield_enabled=True, collision_threshold=1e-4,
                 reward_fn=None, sensor_energy_policy=None, efficient_shield=False):
        cfg = load_config(config)
        sensor_config = sensor_config or SensorConfig(range_m=cfg["sensor_range_m"])
        tracker_config = tracker_config or TrackerConfig(
            dt=cfg["dt"], position_noise_m=sensor_config.position_noise_m,
            velocity_noise_mps=sensor_config.velocity_noise_mps)
        if not np.isclose(tracker_config.dt, cfg["dt"]):
            raise ValueError("Tracker dt must match the environment dt")
        self.member2_sensor = ActiveSensor(sensor_config)
        self._sensor_reference = sensor_config
        self.sensor_energy_policy = sensor_energy_policy
        self.member2_tracker = KalmanTracker(tracker_config)
        self.collision_predictor = CollisionPredictor(hard_body_radius=cfg["sat_radius_m"] + 0.5)
        shield_class = EfficientShield if efficient_shield else SafetyShield
        self.member2_shield = shield_class(
            predictor=self.collision_predictor, threshold=collision_threshold,
            max_dv_per_step=cfg["max_dv_per_step"], dry_mass_kg=cfg["dry_mass_kg"],
            isp_s=cfg["isp_s"], orbital_mean_motion=mean_motion(cfg["altitude_km"] * 1e3),
            dt=cfg["dt"]) if shield_enabled else None
        super().__init__(cfg, render_mode=render_mode, sensor=self.member2_sensor,
                         tracker=self.member2_tracker, shield=self.member2_shield or IdentityShield(),
                         reward_fn=reward_fn)

    def reset(self, *, seed=None, options=None):
        # Do not let noisy sensing consume Member 1's threat-generation stream.
        # An explicit seed repeats the sensor stream; reset(None) continues it.
        if seed is not None or self.member2_sensor.rng is None:
            self.member2_sensor.rng = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=(2,)))
        self.member2_sensor.config = self._sensor_reference
        self.member2_sensor.reset()
        self.member2_tracker.reset()
        if self.member2_shield is not None:
            self.member2_shield.reset()
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.sensor_energy_policy is not None:
            energy = self.sensor_energy_policy.energy_for(self.sat, self.tracks)
            self.member2_sensor.config = powered_sensor(energy, self._sensor_reference)
        self.member2_sensor.last_energy_j = 0.0
        return super().step(action)

    def _info(self, dv, min_miss, collision):
        info = super()._info(dv, min_miss, collision)
        info.update(sensor_energy_j=self.member2_sensor.energy_j,
                    pulse_energy_j=self.member2_sensor.last_energy_j)
        ordered = sorted(self.tracks, key=lambda tr: np.linalg.norm(tr.pos - self.sat[:3]))[:self.K]
        info["track_estimates"] = [dict(id=tr.id, pos=tr.pos.copy(), vel=tr.vel.copy(),
                                        cov=tr.cov.copy()) for tr in ordered]
        shield = self.member2_shield
        info["shield_status"] = shield.last_status if shield else "disabled"
        info["shield_interventions"] = shield.interventions if shield else 0
        info["shield_risk_before"] = shield.last_risk_before if shield else 0.0
        info["shield_risk_after"] = shield.last_risk_after if shield else 0.0
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/easy.yaml")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--no-shield", action="store_true")
    parser.add_argument("--pulse-period", type=int, default=2,
                        help="Scan every N simulation steps (default: 2)")
    parser.add_argument("--pulse-energy", type=float, default=10.0,
                        help="Joules per pulse; changes modelled signal strength (default: 10)")
    parser.add_argument("--adaptive-energy", type=float,
                        help="Optional boosted joules per pulse during an estimated encounter within 6 s")
    parser.add_argument("--reward", choices=("member3", "placeholder"), default="member3")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be a positive integer")
    if args.pulse_period < 1:
        parser.error("--pulse-period must be a positive integer")
    if not np.isfinite(args.pulse_energy) or args.pulse_energy <= 0:
        parser.error("--pulse-energy must be finite and positive")
    if args.adaptive_energy is not None and (not np.isfinite(args.adaptive_energy)
                                             or args.adaptive_energy < args.pulse_energy):
        parser.error("--adaptive-energy must be finite and at least --pulse-energy")
    cfg = load_config(args.config)
    reward_fn = None
    if args.reward == "member3":
        from orbit_rl_member3_repo_branch.rewards import OrbitReward, RewardConfig
        reward_fn = OrbitReward(RewardConfig.for_orbit_env(cfg,
                                pulse_energy_key="pulse_energy_j", default_pulse_energy=10.0,
                                w_pulse=0.0005))
    sensor_config = powered_sensor(args.pulse_energy, SensorConfig(range_m=cfg["sensor_range_m"]))
    energy_policy = (AdaptiveEnergyPolicy(args.pulse_energy, args.adaptive_energy)
                     if args.adaptive_energy is not None else None)
    env = Member2Env(cfg, render_mode="human" if args.render else None,
                     sensor_config=sensor_config, sensor_energy_policy=energy_policy,
                     shield_enabled=not args.no_shield, reward_fn=reward_fn)
    try:
        _, info = env.reset(seed=args.seed)
        total_reward = 0.0
        for k in range(args.steps):
            # Diagnostic policy; the shield reviews every proposed coast action.
            action = np.array([0, 0, 0, 1 if k % args.pulse_period == 0 else -1], np.float32)
            _, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        print(f"steps={env.steps} collision={info['collision']} tracks={len(env.tracks)} "
              f"pulses={info['pulses']} energy={info['sensor_energy_j']:.1f} J "
              f"dv={env.dv_used:.3f} m/s interventions={info['shield_interventions']} "
              f"status={info['shield_status']} reward={total_reward:.3f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
