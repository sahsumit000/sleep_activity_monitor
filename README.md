# Sleep Activity Monitoring

Studies movement patterns during sleep using **privacy-conscious sensor or video data**.
Everything lives in this one folder.

## Quick start
```bash
pip install -r requirements.txt
python main.py demo                                   # simulate a night + analyse it
python main.py analyze data/sample_night.csv --fs 5   # your own CSV: time_s,accel_g[,cop_x]
python main.py video bedroom.mp4                      # needs: pip install opencv-python
python main.py purge output --days 30                 # delete old derived files
python -m pytest -q                                   # run tests
```
Results land in `output/`: `sleep_report.png`, `summary.json`, `summary.md`, `epochs.csv`.

## What it measures
Time in bed, sleep onset latency, total sleep time, wake after sleep onset, awakenings,
sleep efficiency, movement events per hour, and posture changes (left / back / right).

## How it works
1. **Input**: wearable/bed accelerometer + mattress pressure centre-of-pressure, *or* camera video.
2. **Per-second activity**: mean absolute acceleration (video: frame-to-frame change).
3. **60 s epochs** scored sleep/wake with a Cole-Kripke-style weighted window (`pipeline.py`).
4. **Movement events** detected by thresholding and merging bursts; **postures** de-noised by run-length filtering.
5. **Report**: metrics and plots.

## Privacy by design (`sleep_monitor/privacy.py`, `video_features.py`)
- Video frames are shrunk to a 24x32 block grid and 16 grey levels *in memory*, then discarded.
  Only a single motion number per second is kept, so faces and bodies are not recoverable.
- Subject IDs: salted HMAC pseudonyms. Timestamps: optional coarsening.
- Shared summaries: optional Laplace noise. Retention: `purge` command.
- No cloud calls; everything runs locally.

## Layout
```
main.py                    CLI
sleep_monitor/config.py    all tunable parameters
sleep_monitor/simulate.py  synthetic night generator
sleep_monitor/pipeline.py  epoching, scoring, events, posture, metrics
sleep_monitor/video_features.py  privacy-preserving motion extraction
sleep_monitor/privacy.py   pseudonyms, noise, retention
sleep_monitor/report.py    plots + JSON/CSV/Markdown
tests/                     pytest suite
data/sample_night.csv      6 h synthetic recording (5 Hz)
output/                    generated reports
```

## Notes
Thresholds in `config.py` are calibrated on the simulator; recalibrate against
reference data (e.g. polysomnography or a validated actigraph) before any real use.
This is a research/hobby tool, not a medical device.
