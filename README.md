# GNSS Position Accuracy Correction

Final year project: reducing position error in raw GNSS data using ML,
benchmarked against RTK ground truth.

## Data
Raw GNSS logs (NovAtel ProPak receiver) + RTK-corrected ground truth.
Data is not included in this repo (see .gitignore) - see src/parse_gnss_log.py
for the parsing pipeline used to process it.

## Pipeline
1. Parse raw NMEA/BESTXYZA logs into a clean CSV (src/parse_gnss_log.py)
2. Parse RTK ground truth logs into a clean CSV
3. Time-align raw vs ground truth
4. Compute baseline error and Kalman filter baseline
5. Train ML correction model
6. Evaluate: raw error vs corrected error, in meters

## Status
In progress
