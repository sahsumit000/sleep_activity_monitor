import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {-1: "Left", 0: "Back", 1: "Right"}


def save_report(result: dict, cfg, out_dir: str, name: str = "sleep_report") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    m = result["metrics"]
    ep_h = cfg.epoch_s / 3600
    n = len(result["asleep"])
    t = np.arange(n) * ep_h

    # ---- figure ----
    rows = 3 if result["posture"] is not None else 2
    fig, ax = plt.subplots(rows, 1, figsize=(11, 2.8 * rows + 0.6), sharex=True)
    ax = np.atleast_1d(ax)
    wake = ~result["asleep"]
    ax[0].bar(t, result["epoch_counts"], width=ep_h, color=np.where(wake, "#d9534f", "#4a78b5"))
    ax[0].set_ylabel("Activity / epoch")
    ax[0].set_title("Movement activity (red = scored wake, blue = scored sleep)")

    hours = int(np.ceil(n * ep_h))
    ev = result["events"]
    hist = np.histogram(ev[:, 0] / 3600 if len(ev) else [], bins=hours, range=(0, hours))[0]
    ax[1].bar(np.arange(hours) + 0.5, hist, width=0.9, color="#6c757d")
    ax[1].set_ylabel("Movements / hour")
    ax[1].set_title("Movement events per hour")

    if result["posture"] is not None:
        p = result["posture"]
        ax[2].step(np.arange(len(p)) / 3600, p, color="#2a9d8f", where="post")
        ax[2].set_yticks(list(LABELS)); ax[2].set_yticklabels(list(LABELS.values()))
        ax[2].set_ylabel("Posture"); ax[2].set_title("Sleeping posture (mattress pressure)")
    ax[-1].set_xlabel("Hours since lights-out")
    fig.tight_layout()
    png = os.path.join(out_dir, f"{name}.png")
    fig.savefig(png, dpi=130); plt.close(fig)

    # ---- json / csv / markdown ----
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(m, f, indent=2)
    with open(os.path.join(out_dir, "epochs.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "minute", "activity", "score", "asleep"])
        for i in range(n):
            w.writerow([i, round(i * cfg.epoch_s / 60, 1), round(float(result["epoch_counts"][i]), 4),
                        round(float(result["score"][i]), 4), int(result["asleep"][i])])
    md = ["# Sleep activity summary", "", "| Metric | Value |", "|---|---|"]
    md += [f"| {k.replace('_', ' ')} | {v} |" for k, v in m.items()]
    md += ["", "_Derived from movement features only. No raw video or identifiable data stored._"]
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md))
    return {"png": png, "json": os.path.join(out_dir, "summary.json")}
