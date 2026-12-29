#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
g++ -std=c++17 -O3 -march=native -fPIC -shared universal.cpp -o universal.so
python -B check.py
python -B global_check.py
