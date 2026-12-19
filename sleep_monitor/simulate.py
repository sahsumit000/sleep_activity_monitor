"""Synthetic night generator (accelerometer + mattress centre-of-pressure).

Lets the whole pipeline run without any real person being recorded.
"""
import numpy as np

STAGE_NAMES = {0: "wake", 1: "light", 2: "deep", 3: "rem"}
EVENT_RATE = {0: 3.0, 1: 0.35, 2: 0.08, 3: 0.25}   # movement events per 30 s epoch
AMPLITUDE = {0: 0.12, 1: 0.05, 2: 0.03, 3: 0.04}   # g
POSTURE_CHANGE_P = {0: 0.30, 1: 0.15, 2: 0.0, 3: 0.10}


def simulate_stages(n_epochs: int, rng) -> np.ndarray:
    """Hypnogram in 30 s epochs: ~90 min cycles, deep early, REM late, a few awakenings."""
    stages = np.ones(n_epochs, dtype=int)
    onset = int(rng.integers(10, 40))
    stages[:onset] = 0
    i, cycle = onset, 0
    while i < n_epochs:
        length = int(rng.normal(180, 15))
        deep = int(length * max(0.05, 0.30 - 0.06 * cycle))
        rem = int(length * min(0.35, 0.12 + 0.07 * cycle))
        light1 = (length - deep - rem) // 2
        light2 = length - deep - rem - light1
        seq = [1] * light1 + [2] * deep + [1] * light2 + [3] * rem
        end = min(n_epochs, i + len(seq))
        stages[i:end] = seq[: end - i]
        i, cycle = end, cycle + 1
    for _ in range(int(rng.poisson(2)) + 1):
        s = int(rng.integers(onset + 60, n_epochs - 20))
        stages[s : s + int(rng.integers(2, 12))] = 0
    stages[-int(rng.integers(4, 12)) :] = 0
    return stages


def simulate_night(hours: float = 8.0, fs: int = 10, seed: int = 0) -> dict:
    if hours < 2:
        raise ValueError("hours must be >= 2")
    rng = np.random.default_rng(seed)
    n_epochs, n = int(hours * 120), int(hours * 3600 * fs)
    stages = simulate_stages(n_epochs, rng)

    accel = rng.normal(0, 0.004, n)
    postures = [(0, 0)]
    current = 0
    for e, st in enumerate(stages):
        for _ in range(rng.poisson(EVENT_RATE[st])):
            t0 = e * 30 + rng.uniform(0, 27)
            dur = rng.uniform(1.0, 4.0)
            amp = AMPLITUDE[st] * rng.lognormal(0, 0.4)
            a = int(t0 * fs)
            b = min(n, a + max(3, int(dur * fs)))
            accel[a:b] += amp * np.hanning(b - a + 2)[1:-1] * rng.normal(0, 1, b - a)
            if rng.random() < POSTURE_CHANGE_P[st] and b - postures[-1][0] > 60 * fs:  # >=60 s dwell
                current = int(rng.choice([p for p in (-1, 0, 1) if p != current]))
                postures.append((b, current))

    cop = np.zeros(n)
    for k, (idx, val) in enumerate(postures):
        nxt = postures[k + 1][0] if k + 1 < len(postures) else n
        cop[idx:nxt] = val
    kernel = np.ones(3 * fs) / (3 * fs)
    cop = np.convolve(cop, kernel, mode="same") + rng.normal(0, 0.05, n)

    return {"t": np.arange(n) / fs, "accel": accel, "cop": cop, "stages": stages, "fs": fs,
            "true_posture_changes": len(postures) - 1}
