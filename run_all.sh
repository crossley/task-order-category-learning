#!/bin/sh
# Run the whole analysis from the raw data. Outputs go to results/ and figures/.
set -e
cd "$(dirname "$0")"
for script in 01_data 02_strategies 03_survival 04_further 05_figures 06_supplement; do
    echo "== $script"
    uv run python "code/$script.py"
done
