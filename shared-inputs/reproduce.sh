#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sh build.sh
python -Bu search.py
python -Bu proof.py
python -Bu transfer.py
sh check.sh
python -B figures.py
cd ..
python -B note.py
