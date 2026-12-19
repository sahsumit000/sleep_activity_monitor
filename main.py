#!/usr/bin/env python3
"""Sleep Activity Monitoring CLI.

  python main.py demo                          # simulate a night and analyse it
  python main.py analyze data/sample_night.csv --fs 5   # CSV: time_s,accel_g[,cop_x]
  python main.py video  bedroom.mp4            # privacy-preserving video analysis
  python main.py purge output --days 30        # delete old derived files
"""
import argparse
import dataclasses
import json

import numpy as np

from sleep_monitor.config import Config
from sleep_monitor.pipeline import analyze, analyze_sensor
from sleep_monitor.privacy import purge_older_than
from sleep_monitor.report import save_report
from sleep_monitor.simulate import simulate_night
from sleep_monitor.video_features import video_file_to_per_second


def show(result, paths):
    print(json.dumps(result["metrics"], indent=2))
    print("Report saved:", paths["png"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo"); d.add_argument("--hours", type=float, default=8)
    d.add_argument("--fs", type=int, default=10); d.add_argument("--seed", type=int, default=1)
    d.add_argument("--out", default="output"); d.add_argument("--save-raw", help="write simulated CSV here")

    a = sub.add_parser("analyze"); a.add_argument("csv"); a.add_argument("--fs", type=int, default=10)
    a.add_argument("--out", default="output")

    v = sub.add_parser("video"); v.add_argument("path"); v.add_argument("--out", default="output")

    p = sub.add_parser("purge"); p.add_argument("directory"); p.add_argument("--days", type=int, default=30)

    args = ap.parse_args()

    if args.cmd == "demo":
        cfg = Config(fs=args.fs)
        night = simulate_night(args.hours, args.fs, args.seed)
        if args.save_raw:
            np.savetxt(args.save_raw, np.column_stack([night["t"], night["accel"], night["cop"]]),
                       delimiter=",", header="time_s,accel_g,cop_x", comments="", fmt="%.4f")
        res = analyze_sensor(night["accel"], night["cop"], cfg)
        show(res, save_report(res, cfg, args.out))
    elif args.cmd == "analyze":
        data = np.loadtxt(args.csv, delimiter=",", skiprows=1)
        cfg = Config(fs=args.fs)
        cop = data[:, 2] if data.shape[1] > 2 else None
        res = analyze_sensor(data[:, 1], cop, cfg)
        show(res, save_report(res, cfg, args.out))
    elif args.cmd == "video":
        cfg = Config()
        res = analyze(video_file_to_per_second(args.path), None, cfg)
        show(res, save_report(res, cfg, args.out))
    elif args.cmd == "purge":
        print("Removed:", purge_older_than(args.directory, args.days))


if __name__ == "__main__":
    main()
