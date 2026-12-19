import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sleep_monitor.config import Config
from sleep_monitor.pipeline import analyze_sensor, analyze
from sleep_monitor.privacy import pseudonymize, add_laplace_noise, coarsen_timestamps
from sleep_monitor.simulate import simulate_night
from sleep_monitor.video_features import (privatize_frame, synthetic_frames,
                                          frames_to_per_second)


def _truth_per_minute(stages):
    s = stages[: len(stages) // 2 * 2].reshape(-1, 2)
    return (s != 0).any(axis=1) & ~(s == 0).all(axis=1) | (s != 0).all(axis=1)


def test_sleep_wake_agreement():
    accs = []
    for seed in range(3):
        night = simulate_night(8, 10, seed)
        res = analyze_sensor(night["accel"], night["cop"], Config())
        truth_sleep = (night["stages"].reshape(-1, 2) != 0).all(axis=1)
        n = min(len(truth_sleep), len(res["asleep"]))
        accs.append((truth_sleep[:n] == res["asleep"][:n]).mean())
    assert np.mean(accs) > 0.85, accs


def test_metrics_plausible():
    night = simulate_night(8, 10, 5)
    m = analyze_sensor(night["accel"], night["cop"])["metrics"]
    assert m["sleep_detected"] and 60 < m["sleep_efficiency_pct"] < 100
    assert m["total_sleep_time_min"] < m["time_in_bed_min"]


def test_posture_changes_close_to_truth():
    night = simulate_night(8, 10, 2)
    res = analyze_sensor(night["accel"], night["cop"])
    from sleep_monitor.pipeline import count_transitions
    detected = count_transitions(res["posture"])      # whole night, incl. pre-onset
    assert abs(detected - night["true_posture_changes"]) <= max(3, 0.2 * night["true_posture_changes"])
    m = res["metrics"]
    assert m["posture_changes"] <= detected


def test_video_frames_are_reduced_and_motion_detected():
    frame = next(synthetic_frames(n_seconds=1))
    small = privatize_frame(frame)
    assert small.shape == (24, 32) and frame.shape == (240, 320)
    per_sec = frames_to_per_second(synthetic_frames(60, 2, range(20, 30)), fps=2)
    assert per_sec[20:30].mean() > 5 * per_sec[:15].mean()


def test_privacy_utils():
    assert pseudonymize("alice", "k") == pseudonymize("alice", "k") != pseudonymize("bob", "k")
    assert "alice" not in pseudonymize("alice", "k")
    assert coarsen_timestamps([61, 119, 120], 60).tolist() == [60, 60, 120]
    assert add_laplace_noise([10.0], epsilon=1.0, seed=0).shape == (1,)
