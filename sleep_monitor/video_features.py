"""Privacy-preserving video motion extraction.

Each frame is immediately reduced to a coarse grid (default 24x32 blocks) and
quantised. Faces, bodies and room details are not recoverable at that size.
Only the frame-to-frame change (a single number per second) leaves this module;
the raw frames are never stored.
"""
import numpy as np


def privatize_frame(frame: np.ndarray, grid=(24, 32), levels=16) -> np.ndarray:
    """Grey-scale -> block-average to `grid` -> quantise. Returns floats in [0, 1]."""
    f = np.asarray(frame, dtype=float)
    if f.ndim == 3:
        f = f.mean(axis=2)
    if f.max() > 1.0:
        f = f / 255.0
    gr, gc = grid
    h, w = f.shape
    f = f[: (h // gr) * gr, : (w // gc) * gc]
    small = f.reshape(gr, f.shape[0] // gr, gc, f.shape[1] // gc).mean(axis=(1, 3))
    return np.round(small * (levels - 1)) / (levels - 1)


class MotionEnergyExtractor:
    """Feed frames one at a time; get a motion-energy value back, keep nothing else."""

    def __init__(self, grid=(24, 32), levels=16):
        self.grid, self.levels, self._prev = grid, levels, None

    def update(self, frame: np.ndarray) -> float:
        small = privatize_frame(frame, self.grid, self.levels)
        energy = 0.0 if self._prev is None else float(np.abs(small - self._prev).mean())
        self._prev = small          # only the tiny grid is retained
        return energy


def frames_to_per_second(frames, fps: float, extractor=None) -> np.ndarray:
    """Iterable of frames -> per-second motion energy (mean over each second)."""
    ex = extractor or MotionEnergyExtractor()
    vals = np.array([ex.update(f) for f in frames])
    per = int(round(fps))
    n = len(vals) // per
    return vals[: n * per].reshape(n, per).mean(axis=1)


def video_file_to_per_second(path: str, sample_fps: int = 2) -> np.ndarray:
    """Read a video file (needs opencv-python) and return per-second motion energy."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install opencv-python to analyse video files: pip install opencv-python") from exc
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    native = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(native / sample_fps)))
    ex, vals, i = MotionEnergyExtractor(), [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            vals.append(ex.update(frame))
        i += 1
    cap.release()
    vals = np.array(vals)
    n = len(vals) // sample_fps
    return vals[: n * sample_fps].reshape(n, sample_fps).mean(axis=1)


def synthetic_frames(n_seconds=60, fps=2, moving=range(20, 30), size=(240, 320), seed=0):
    """Generator of fake camera frames (a blob moves during the `moving` seconds)."""
    rng = np.random.default_rng(seed)
    for i in range(n_seconds * fps):
        frame = 0.2 + rng.normal(0, 0.005, size)
        if (i // fps) in moving:
            r = int(60 + 40 * np.sin(i)); c = int(100 + 80 * np.cos(i))
            frame[r : r + 50, c : c + 50] += 0.5
        yield np.clip(frame, 0, 1)
