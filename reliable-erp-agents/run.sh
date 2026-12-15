#!/usr/bin/env sh
# Run the three stories and the regression checks. Each script asserts
# the behaviour it shows, so a non-zero exit means something changed.
set -e
cd "$(dirname "$0")"
for f in story_1_demo.py story_2_guarded.py story_3_monday.py regression_checks.py; do
  echo "== $f"
  uv run python "$f"
done
