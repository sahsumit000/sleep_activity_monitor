"""Signals -> epochs -> sleep/wake -> movement events, posture changes, metrics."""
import numpy as np

from .config import Config


def per_second_activity(accel: np.ndarray, fs: int) -> np.ndarray:
    n = len(accel) // fs
    return np.abs(accel[: n * fs]).reshape(n, fs).mean(axis=1)


def to_epochs(per_sec: np.ndarray, cfg: Config) -> np.ndarray:
    counts = np.clip(per_sec - cfg.noise_floor, 0, None)
    n = len(counts) // cfg.epoch_s
    return counts[: n * cfg.epoch_s].reshape(n, cfg.epoch_s).sum(axis=1)


def detect_events(per_sec: np.ndarray, cfg: Config) -> np.ndarray:
    """Return array of (start_s, duration_s, peak) for each movement event."""
    active = np.where(per_sec > cfg.event_threshold)[0]
    if len(active) == 0:
        return np.zeros((0, 3))
    events, start, prev = [], active[0], active[0]
    for s in active[1:]:
        if s - prev > cfg.merge_gap_s:
            events.append((start, prev - start + 1, per_sec[start : prev + 1].max()))
            start = s
        prev = s
    events.append((start, prev - start + 1, per_sec[start : prev + 1].max()))
    return np.array(events, dtype=float)


def score_sleep_wake(epoch_counts: np.ndarray, cfg: Config):
    """Weighted-window score (Cole-Kripke style). Returns (score, asleep_mask)."""
    w = np.array(cfg.window_weights, dtype=float)
    w /= w.sum()
    offsets = range(-4, 3)
    padded = np.pad(epoch_counts, (4, 2))
    score = sum(wi * padded[4 + o : 4 + o + len(epoch_counts)] for wi, o in zip(w, offsets))
    return score, score <= cfg.wake_threshold


def posture_classes(cop: np.ndarray, cfg: Config) -> np.ndarray:
    """Centre-of-pressure -> per-second posture class (-1 left, 0 back, +1 right), de-noised."""
    n = len(cop) // cfg.fs
    cls = np.clip(np.round(cop[: n * cfg.fs].reshape(n, cfg.fs).mean(axis=1)), -1, 1).astype(int)
    runs, start = [], 0                                 # run-length encode
    for i in range(1, n + 1):
        if i == n or cls[i] != cls[start]:
            runs.append([cls[start], i - start]); start = i
    cleaned = []
    for val, length in runs:                            # absorb short runs into the previous posture
        if cleaned and length < cfg.posture_min_run_s:
            cleaned[-1][1] += length
        elif cleaned and cleaned[-1][0] == val:
            cleaned[-1][1] += length
        else:
            cleaned.append([val, length])
    return np.concatenate([np.full(l, v) for v, l in cleaned]) if cleaned else cls


def count_transitions(cls: np.ndarray) -> int:
    return int((np.diff(cls) != 0).sum())


def sleep_metrics(asleep, events, cfg, posture=None) -> dict:
    n = len(asleep)
    ep_min = cfg.epoch_s / 60
    onset = next((i for i in range(n - cfg.min_onset_epochs + 1)
                  if asleep[i : i + cfg.min_onset_epochs].all()), None)
    if onset is None:
        return {"time_in_bed_min": n * ep_min, "sleep_detected": False}
    end = int(np.where(asleep)[0].max())
    period = asleep[onset : end + 1]
    wake_runs, run = 0, 0
    for a in period:
        run = 0 if a else run + 1
        if not a and run == cfg.min_awake_epochs:
            wake_runs += 1
    tst = int(period.sum()) * ep_min
    period_h = len(period) * ep_min / 60
    ev_in_period = int(((events[:, 0] >= onset * cfg.epoch_s) &
                        (events[:, 0] < (end + 1) * cfg.epoch_s)).sum()) if len(events) else 0
    m = {
        "sleep_detected": True,
        "time_in_bed_min": round(n * ep_min, 1),
        "sleep_onset_latency_min": round(onset * ep_min, 1),
        "total_sleep_time_min": round(tst, 1),
        "wake_after_sleep_onset_min": round(float((~period).sum()) * ep_min, 1),
        "awakenings": wake_runs,
        "sleep_efficiency_pct": round(100 * tst / (n * ep_min), 1),
        "movement_events_per_hour": round(ev_in_period / period_h, 2),
    }
    if posture is not None:
        seg = posture[onset * cfg.epoch_s : (end + 1) * cfg.epoch_s]
        m["posture_changes"] = count_transitions(seg)
        m["posture_changes_per_hour"] = round(m["posture_changes"] / period_h, 2)
    return m


def analyze(per_sec: np.ndarray, cop=None, cfg: Config = None) -> dict:
    cfg = cfg or Config()
    counts = to_epochs(per_sec, cfg)
    score, asleep = score_sleep_wake(counts, cfg)
    events = detect_events(per_sec, cfg)
    posture = posture_classes(cop, cfg) if cop is not None else None
    return {"per_sec": per_sec, "epoch_counts": counts, "score": score, "asleep": asleep,
            "events": events, "posture": posture,
            "metrics": sleep_metrics(asleep, events, cfg, posture)}


def analyze_sensor(accel, cop, cfg: Config = None) -> dict:
    cfg = cfg or Config()
    return analyze(per_second_activity(accel, cfg.fs), cop, cfg)
