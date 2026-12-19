from dataclasses import dataclass


@dataclass
class Config:
    # --- signal / epoching ---
    fs: int = 10                    # sensor sampling rate (Hz)
    epoch_s: int = 60               # scoring epoch length (seconds)
    noise_floor: float = 0.004      # per-second mean |accel| considered sensor noise (g)

    # --- movement events ---
    event_threshold: float = 0.015  # per-second activity that counts as movement (g)
    merge_gap_s: int = 3            # merge movement bursts closer than this

    # --- sleep / wake scoring (Cole-Kripke-style weighted window) ---
    # weights for epochs t-4 .. t+2, normalised at runtime
    window_weights: tuple = (106, 54, 58, 76, 230, 74, 67)
    wake_threshold: float = 0.12    # weighted activity above this => wake
    min_onset_epochs: int = 5       # consecutive sleep epochs to define sleep onset
    min_awake_epochs: int = 2       # wake bout length that counts as an awakening

    # --- posture (mattress pressure centre-of-pressure) ---
    posture_min_run_s: int = 30     # postures shorter than this are treated as noise

    # --- privacy ---
    video_grid: tuple = (24, 32)    # frames are reduced to rows x cols blocks
    video_levels: int = 16          # grey-level quantisation after reduction
    retention_days: int = 30        # derived data older than this can be purged
