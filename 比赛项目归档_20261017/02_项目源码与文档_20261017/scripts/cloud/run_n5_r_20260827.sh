#!/usr/bin/env bash
set -uo pipefail

BUNDLE_ROOT=/root/work/n5_4090_bundle
OUTPUT_ROOT=/root/work/n5_runs/n5_r
EXIT_FILE=/root/work/n5_runs/n5_r.exit_code

/usr/local/miniconda3/bin/python3.13 \
  "$BUNDLE_ROOT/scripts/n5_cloud_runner.py" \
  --bundle-root "$BUNDLE_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --candidate N5.R \
  --stage all
code=$?
printf '%s\n' "$code" > "$EXIT_FILE"
exit "$code"
