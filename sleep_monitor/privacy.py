"""Privacy helpers.

Design principles
-----------------
* Data minimisation: only derived features (movement energy, posture class) are
  ever stored. Raw video frames are reduced to a tiny block grid in memory and
  discarded immediately; nothing identifiable can be reconstructed from it.
* Pseudonymisation: subject IDs are replaced by salted HMAC digests.
* Coarsening: timestamps can be rounded before sharing.
* Noise: optional Laplace noise for shared summary statistics.
* Retention: derived files can be purged after a set number of days.
"""
import hashlib
import hmac
import os
import time

import numpy as np


def pseudonymize(subject_id: str, secret: str) -> str:
    """Stable, non-reversible pseudonym for a subject ID."""
    digest = hmac.new(secret.encode(), subject_id.encode(), hashlib.sha256).hexdigest()
    return digest[:16]


def coarsen_timestamps(t_seconds, resolution_s: int = 60):
    """Round timestamps down to `resolution_s` to reduce re-identification risk."""
    t = np.asarray(t_seconds, dtype=float)
    return np.floor(t / resolution_s) * resolution_s


def add_laplace_noise(values, epsilon: float, sensitivity: float = 1.0, seed=None):
    """Laplace mechanism for releasing aggregate numbers (smaller epsilon = more privacy)."""
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    rng = np.random.default_rng(seed)
    return np.asarray(values, dtype=float) + rng.laplace(0, sensitivity / epsilon, np.shape(values))


def purge_older_than(directory: str, days: int, extensions=(".csv", ".json", ".md", ".png")) -> list:
    """Delete derived files older than `days`. Returns the list of removed paths."""
    removed, cutoff = [], time.time() - days * 86400
    if not os.path.isdir(directory):
        return removed
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and name.endswith(extensions) and os.path.getmtime(path) < cutoff:
            os.remove(path)
            removed.append(path)
    return removed
