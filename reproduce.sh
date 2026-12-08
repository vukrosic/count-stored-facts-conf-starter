#!/bin/sh
# Main protocol: grid.jsonl (9 runs, 7-12 s each on one laptop CPU thread). Each run's result is checked against grid.jsonl.
set -e
cd "$(dirname "$0")"
python3 analysis/rerun_grid.py grid.jsonl
