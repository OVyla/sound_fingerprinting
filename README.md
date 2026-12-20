# Music Fingerprint Compression: How Small Can a Fingerprint Be?

Oriol Vilà i Sànchez (70099737)  
Computer-based Sound Production Lab — Faculty of Computer and Information Science, University of Ljubljana

## Overview

This project implements a Shazam-like audio fingerprinting system (Wang, 2003) evaluated on 1,000 tracks from the `fma_small` dataset (plus 200 out-of-database tracks), and tests three ways to reduce the memory footprint of the index:

1. **Frequency quantization (`k`)**: keeping fewer bits per frequency bin.
2. **Graph sparsification (`F`, `peaks_per_sec`)**: reducing target-zone fan-out and peak density.
3. **Compact array storage (`CompactArrayIndex`)**: replacing the Python `dict` index with sorted `uint32`/`uint16` NumPy arrays searched via binary search.

## Project Structure

- `code/audio.py` — audio loading, resampling to 8 kHz, slicing, and noise mixing.
- `code/constellation.py` — STFT spectrogram and 2D local peak extraction.
- `code/hashing.py` — landmark pairing and bit-packed hashes.
- `code/index.py` — baseline Python dictionary inverted index.
- `code/compression_strategies.py` — frequency quantization and `CompactArrayIndex`.
- `code/matcher.py` — offset-histogram voting matcher.
- `code/evaluation.py` — dataset split, reproducible query generation, and evaluation metrics.
- `code/main.py` — builds an index and evaluates a given configuration.
- `code/summarize_results.py` — calibrates thresholds (`FPR <= 1%` on `dev`) and generates summary tables and plots.
- `run_experiments.sh` — runs all experiments and generates all figures.

## Setup and Usage

1. Download `fma_small.zip` from the [FMA repository (`mdeff/fma`)](https://github.com/mdeff/fma) and extract the audio folders (`000/`, `001/`, ...) under `data/raw/fma_small/`.
2. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Reproduce all experiments, tables, and figures:

```bash
./run_experiments.sh
```

The final summary table is written to `output/reports/summary_results.md` (and `.csv`), and all plots are saved in `output/figures/`.

Or run a single configuration manually:

```bash
python code/main.py --k 9 --fan-out 5 --peaks-per-sec 5 --index-type compact
python code/summarize_results.py
```
