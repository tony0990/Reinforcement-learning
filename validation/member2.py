"""Generate synthetic Member 2 validation figures and inspectable metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from env.interfaces import Detection, Threat
from member2 import Member2Env
from safety import CollisionPredictor
from sensing import ActiveSensor, SensorConfig
from tracking import KalmanTracker


def tracking_trial():
    rng = np.random.default_rng(42)
    tracker = KalmanTracker()
    raw_error, filtered_error, time = [], [], []
    for k in range(150):
        pos = np.array([1000 + 30*k, -2*k, k], float)
        vel = np.array([30., -2, 1])
        detections = []
        if k % 3 == 0:
            measured = pos + rng.normal(0, 5, 3)
            detections = [Detection(1, measured, vel + rng.normal(0, 0.1, 3))]
            raw_error.append(np.linalg.norm(measured - pos))
            time.append(k)
        tracks = tracker.update(detections)
        if detections:
            filtered_error.append(np.linalg.norm(tracks[0].pos - pos))
    raw, filtered = np.array(raw_error), np.array(filtered_error)
    return np.array(time), raw, filtered


def shield_trial(enabled):
    sensor = SensorConfig(reference_probability=1, position_noise_m=0.1, velocity_noise_mps=0.01)
    env = Member2Env(dict(threats={"rate_per_step": 0.0}), sensor_config=sensor,
                     shield_enabled=enabled)
    times, misses = [], []
    try:
        env.reset(seed=3)
        env.threats.append(Threat(1, "debris", np.array([100., 0, 0]), np.array([-10., 0, 0]), 0.3))
        for _ in range(12):
            _, _, term, trunc, info = env.step([0, 0, 0, 1])
            times.append(env.t)
            misses.append(info["min_miss"])
            if term or trunc:
                break
        summary = dict(collision=bool(info["collision"]),
                       minimum_swept_miss_m=float(min(misses)),
                       interventions=int(info["shield_interventions"]),
                       total_dv_mps=float(env.dv_used), sensor_energy_j=float(info["sensor_energy_j"]))
        return times, misses, summary
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/member2")
    args = parser.parse_args()
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    fig.suptitle("Member 2 validation: deterministic synthetic scenarios", fontsize=16)
    sensor = ActiveSensor()
    ranges = np.linspace(10_000, sensor.config.range_m, 300)
    for radius in (0.001, 0.01, 0.05):
        probabilities = [sensor.detection_probability(r, radius) for r in ranges]
        axes[0, 0].plot(ranges / 1000, probabilities, label=f"radius {radius*1000:g} mm")
    axes[0, 0].set(title="Sensor: size and distance affect discovery", xlabel="Range (km)",
                   ylabel="Detection probability", ylim=(-0.02, 1.02))
    axes[0, 0].legend()
    times, raw, filtered = tracking_trial()
    axes[0, 1].plot(times, raw, alpha=0.65, label="Raw measurements")
    axes[0, 1].plot(times, filtered, label="Kalman estimates")
    axes[0, 1].set(title="Tracking: a pulse every 3 seconds", xlabel="Time (s)", ylabel="Position error (m)")
    axes[0, 1].legend()
    predictor = CollisionPredictor(sigma_vel=0)
    miss = np.linspace(0, 80, 200)
    pc = [predictor.assess([1000, m, 0], [-100, 0, 0], 5).collision_probability for m in miss]
    axes[1, 0].semilogy(miss, np.maximum(pc, 1e-14))
    axes[1, 0].axhline(1e-4, color="tab:red", ls="--", label="Configured threshold 1e-4")
    axes[1, 0].set(title="Prediction: 5 m isotropic position uncertainty", xlabel="Nominal miss distance (m)",
                   ylabel="Collision probability", ylim=(1e-10, 1))
    axes[1, 0].legend()
    scenarios = {}
    for enabled in (False, True):
        t, m, summary = shield_trial(enabled)
        name = "shield_on" if enabled else "shield_off"
        scenarios[name] = summary
        label = ("Shield on" if enabled else "Shield off") + (" (collision)" if summary["collision"] else " (survived)")
        axes[1, 1].plot(t, m, marker="o", label=label)
    axes[1, 1].axhline(5.3, color="tab:red", ls="--", label="True combined hard-body radius")
    axes[1, 1].set(title="Integration: one known approaching object", xlabel="Time (s)",
                   ylabel="Minimum separation during each step (m)")
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.savefig(destination / "validation.png", dpi=150)
    plt.close(fig)
    # Skip the first six measurements (filter warm-up) for error comparison.
    summary = dict(seed=42, shield_seed=3, pulse_interval_s=3,
                   tracking_raw_rmse_m=float(np.sqrt(np.mean(raw[6:] ** 2))),
                   tracking_filtered_rmse_m=float(np.sqrt(np.mean(filtered[6:] ** 2))),
                   scenarios=scenarios,
                   scope="Synthetic module validation only; not an all-agent benchmark")
    (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {destination / 'validation.png'}")


if __name__ == "__main__":
    main()
