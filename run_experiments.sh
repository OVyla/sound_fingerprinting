#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
PYTHON=".venv/bin/python"

# 0. Baseline (k=9, F=5, pps=15, dict)
$PYTHON code/main.py --k 9 --fan-out 5 --peaks-per-sec 15 --index-type dict \
    --experiment definitive_baseline --report-name output_12_definitive_baseline

# strat 1: Frequency quantization (k)
for k in 8 7 6 5 4; do
    $PYTHON code/main.py --k "$k" --fan-out 5 --peaks-per-sec 15 --index-type dict \
        --experiment quantization --report-name "output_hop256_quant_k${k}"
done

# strat 2: Fan-out (F)
for F in 1 2 3 8; do
    $PYTHON code/main.py --k 9 --fan-out "$F" --peaks-per-sec 15 --index-type dict \
        --experiment fan_out --report-name "output_hop256_fanout_F${F}"
done

# Strat 2: Peak density (peaks_per_sec)
for pps in 5 10 20; do
    $PYTHON code/main.py --k 9 --fan-out 5 --peaks-per-sec "$pps" --index-type dict \
        --experiment peaks_per_sec --report-name "output_hop256_pps_${pps}"
done

# Strategy 3: Compact NumPy arrays (uncompressed & compressed)
$PYTHON code/main.py --k 9 --fan-out 5 --peaks-per-sec 15 --index-type compact_uncompressed \
    --experiment compact --report-name output_hop256_compact_uncompressed

$PYTHON code/main.py --k 9 --fan-out 5 --peaks-per-sec 15 --index-type compact \
    --experiment compact --report-name output_hop256_compact

# COmbination of strategies 2b and 3
for pps in 10 5; do
    $PYTHON code/main.py --k 9 --fan-out 5 --peaks-per-sec "$pps" --index-type compact \
        --experiment compact_pps --report-name "output_hop256_compact_pps_${pps}"
done

# 5. Summary tables and figures
$PYTHON code/summarize_results.py
$PYTHON code/constellation.py
